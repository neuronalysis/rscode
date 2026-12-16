//! Demand-driven Windows frames, including idle device recovery and manipulation tails.

use super::device_wake::DeviceWake;
use crate::direct_manipulation::DirectManipulationHandler;
use crate::{DrawCoordinator, SafeHwnd, WindowsWindow, WindowsWindowInner};
use gpui::{DispatchEventResult, PlatformInput, WindowVisibility};
use gpui_util::ResultExt;
use std::{
    cell::Cell,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU8, Ordering},
    },
    time::{Duration, Instant},
};
use windows::Win32::{
    Foundation::HWND,
    Graphics::{
        Direct3D11::ID3D11Device,
        DirectManipulation::{DIRECTMANIPULATION_INERTIA, DIRECTMANIPULATION_RUNNING},
        Gdi::ValidateRect,
    },
    UI::WindowsAndMessaging::IsWindow,
};

/// How long a touchpad contact keeps Direct Manipulation updating before its gesture starts.
const CONTACT_POLL: Duration = Duration::from_secs(1);

/// Bounded wakeup interval used only while at least one live, visible, non-minimized
/// window is cloaked by DWM (e.g. on another virtual desktop) and holds a deferred
/// frame, since Windows sends no window message on uncloak. Hidden, minimized, and
/// idle windows wake on window messages or new requests with 0 wakeups/sec.
const DEFERRED_POLL: Duration = Duration::from_millis(250);

/// Fallback poll interval when Windows cannot register a device-removal notification.
const NO_DEVICE_NOTIFICATION_POLL: Duration = Duration::from_secs(1);

#[derive(Default)]
pub(crate) struct FrameWake {
    pending: parking_lot::Mutex<bool>,
    changed: parking_lot::Condvar,
}

impl FrameWake {
    pub(crate) fn request(&self) {
        *self.pending.lock() = true;
        // A replacement GPU thread may start before the previous one exits.
        self.changed.notify_all();
    }

    #[cfg(test)]
    pub(crate) fn wait(&self, stopped: &AtomicBool, device_notifications: bool) -> bool {
        self.wait_inner(stopped, device_notifications, false)
    }

    fn wait_inner(
        &self,
        stopped: &AtomicBool,
        device_notifications: bool,
        poll_deferred: bool,
    ) -> bool {
        let timeout = if poll_deferred {
            Some(DEFERRED_POLL)
        } else if !device_notifications {
            // Keep recovery available if Windows cannot register a device notification.
            Some(NO_DEVICE_NOTIFICATION_POLL)
        } else {
            None
        };
        let deadline = timeout.map(|limit| Instant::now() + limit);
        let mut pending = self.pending.lock();
        while !*pending && !stopped.load(Ordering::Acquire) {
            match deadline {
                Some(deadline) => {
                    if self.changed.wait_until(&mut pending, deadline).timed_out() {
                        break;
                    }
                }
                None => self.changed.wait(&mut pending),
            }
        }
        if stopped.load(Ordering::Acquire) {
            return false;
        }
        *pending = false;
        true
    }
}

const PENDING: u8 = 1 << 0;
const DEFERRED: u8 = 1 << 1;

pub(crate) struct FrameRequest {
    /// Bitmask of [`PENDING`] (a request has woken the VSync worker) and
    /// [`DEFERRED`] (a pending request was discarded while the window was not
    /// presentable and should be delivered once the window becomes presentable
    /// again).
    state: AtomicU8,
    hwnd: Option<SafeHwnd>,
    wake: Arc<FrameWake>,
}

impl FrameRequest {
    #[cfg(test)]
    pub(crate) fn new(wake: Arc<FrameWake>) -> Self {
        Self {
            state: AtomicU8::new(0),
            hwnd: None,
            wake,
        }
    }

    fn with_hwnd(hwnd: HWND, wake: Arc<FrameWake>) -> Self {
        Self {
            state: AtomicU8::new(0),
            hwnd: Some(SafeHwnd::from(hwnd)),
            wake,
        }
    }

    pub(crate) fn request(&self) {
        // A request already pending has woken the worker, which has yet to take it.
        if self.state.fetch_or(PENDING, Ordering::AcqRel) & PENDING == 0 {
            self.wake.request();
        }
    }

    /// Starts scheduling after the window is added to the worker's tracked list.
    pub(crate) fn start(&self) {
        // A creation-time request may have woken the worker before registration.
        self.state.fetch_or(PENDING, Ordering::Release);
        self.wake.request();
    }

    /// Atomically moves [`PENDING`] to [`DEFERRED`] for a non-presentable window
    /// so future `request()` calls can still wake the worker instead of seeing a
    /// stale pending bit forever, while remembering that a frame was requested.
    /// Returns `true` if a pending request was moved to [`DEFERRED`].
    pub(crate) fn discard(&self) -> bool {
        let mut state = self.state.load(Ordering::Acquire);
        loop {
            if state & PENDING == 0 {
                return false;
            }
            let next = (state & !PENDING) | DEFERRED;
            match self
                .state
                .compare_exchange_weak(state, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(actual) => state = actual,
            }
        }
    }

    pub(crate) fn has_deferred(&self) -> bool {
        self.state.load(Ordering::Acquire) & DEFERRED != 0
    }

    /// Re-arms the worker when a window with a deferred request becomes
    /// presentable again or receives input.
    pub(crate) fn resume_deferred(&self) {
        let mut state = self.state.load(Ordering::Acquire);
        loop {
            if state & DEFERRED == 0 {
                return;
            }
            let next = (state & !DEFERRED) | PENDING;
            match self
                .state
                .compare_exchange_weak(state, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(prev) => {
                    if prev & PENDING == 0 {
                        self.wake.request();
                    }
                    return;
                }
                Err(actual) => state = actual,
            }
        }
    }

    pub(crate) fn take(&self) -> bool {
        self.state.swap(0, Ordering::AcqRel) != 0
    }

    fn is_presentable(&self) -> bool {
        self.hwnd
            .is_some_and(|hwnd| crate::window::is_window_presentable(hwnd.as_raw()))
    }

    /// Whether this window is live, visible, not minimized, and currently cloaked
    /// by DWM. Only cloaked windows need the bounded poll because Windows sends
    /// no message on uncloak; hidden and minimized windows wake on `WM_SHOWWINDOW`
    /// / `WM_SIZE` via `on_visibility_change` and `minimize_restore::on_restored`.
    fn is_cloaked_visible(&self) -> bool {
        self.hwnd.is_some_and(|hwnd| {
            let hwnd = hwnd.as_raw();
            crate::window::is_window_shown(hwnd) && crate::window::is_cloaked(hwnd)
        })
    }
}

/// The VSync worker's side of the schedule: its wake, and the device-removal registration
/// that lets it sleep without polling for device loss.
pub(crate) struct Worker {
    wake: Arc<FrameWake>,
    device_wake: Option<DeviceWake>,
}

impl Worker {
    pub(crate) fn new(wake: Arc<FrameWake>, device: &ID3D11Device) -> Self {
        let device_wake = DeviceWake::start(device, &wake);
        Self { wake, device_wake }
    }

    pub(crate) fn wait(&self, stopped: &AtomicBool) -> bool {
        let poll_deferred = HAS_DEFERRED.replace(false);
        self.wake
            .wait_inner(stopped, self.device_wake.is_some(), poll_deferred)
    }

    /// Registers for removal of the device that replaced a lost one.
    pub(crate) fn watch(&mut self, device: &ID3D11Device) {
        self.device_wake = DeviceWake::start(device, &self.wake);
    }

    /// After the session's device monitor ran: registers for removal of the device it
    /// recreated, if it recreated one.
    pub(crate) fn watch_recovered(&mut self, device: &WatchedDevice) {
        if let Some(recovered) = device.0.lock().1.take() {
            self.watch(&recovered);
        }
    }
}

/// The device the VSync worker registers for removal: the session's device, and the one
/// zed#67885's device monitor recreated after a loss, until the worker takes it.
#[derive(Clone)]
pub(crate) struct WatchedDevice(Arc<parking_lot::Mutex<(ID3D11Device, Option<ID3D11Device>)>>);

impl WatchedDevice {
    pub(crate) fn new(graphics: &crate::graphics::GraphicsSession) -> Self {
        let device = gpui_renderer_d3d11::fast::device(graphics);
        Self(Arc::new(parking_lot::Mutex::new((device, None))))
    }

    /// Called from the device monitor's recovery callback with the new session snapshot.
    pub(crate) fn recovered(&self, graphics: &crate::graphics::GraphicsSession) {
        let device = gpui_renderer_d3d11::fast::device(graphics);
        let mut watched = self.0.lock();
        watched.0 = device.clone();
        watched.1 = Some(device);
    }

    pub(crate) fn device(&self) -> ID3D11Device {
        self.0.lock().0.clone()
    }
}

pub(crate) fn frame_wake(coordinator: &DrawCoordinator) -> Arc<FrameWake> {
    coordinator.fast_frame_wake.clone()
}

/// Drops a pending request for a non-presentable window so `FrameRequest::request`
/// never stalls on a stale `PENDING` bit after the worker goes back to sleep.
///
/// Re-checks presentability after clearing `PENDING`: if the window became
/// presentable between the worker's initial check and `discard()` (for example,
/// `ShowWindow` followed immediately by `request()`), re-arms the worker so that
/// transition cannot miss a wakeup. Otherwise, if the window is cloaked by DWM
/// while still holding a deferred frame, marks `HAS_DEFERRED` so the next worker
/// sleep uses a bounded timeout to catch silent uncloaking; hidden and minimized
/// windows do not poll and instead wake via visibility/restore notifications.
pub(crate) fn discard_request(request: &FrameRequest) {
    let discarded = request.discard();
    if request.has_deferred() {
        if discarded && request.is_presentable() {
            request.resume_deferred();
        } else if request.is_cloaked_visible() {
            HAS_DEFERRED.set(true);
        }
    }
}

/// Takes a window's pending request; the worker redraws only windows that asked for a frame.
pub(crate) fn take_request(hwnd: HWND, request: &FrameRequest) -> bool {
    #[cfg(test)]
    crate::fast::native_tests::before_frame_request(hwnd);
    // The main thread may destroy a window while the VSync thread still holds its handle;
    // skip it instead of letting the caller call RedrawWindow on an invalid HWND.
    request.take() && unsafe { IsWindow(Some(hwnd)) }.as_bool()
}

/// A gap longer than this between frames means the worker woke from idle.
const IDLE_GAP: std::time::Duration = std::time::Duration::from_millis(40);

thread_local! {
    static LAST_FRAME: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
    /// Set by `discard_request` during a worker sweep whenever at least one live
    /// DWM-cloaked window still holds a `DEFERRED` frame; consumed and reset
    /// by `Worker::wait` before sleeping.
    static HAS_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Waits for the VSync that paces the next frame on the VSync worker thread.
///
/// A worker woken from idle draws at once: DWM has nothing queued for the window, so the
/// Present lands at the next composition anyway, while `DwmFlush` after an idle period tends
/// to return early and fall back to sleeping a full interval. Frames that follow closely stay
/// on VSync, so continuous animation cannot spin.
pub(crate) fn next(vsync: &crate::vsync::VSyncProvider) -> gpui::FrameRequestSource {
    let idle = LAST_FRAME.get().is_none_or(|at| at.elapsed() > IDLE_GAP);
    let source = if idle {
        gpui::FrameRequestSource::LocalSchedule
    } else {
        vsync.wait_for_vsync()
    };
    LAST_FRAME.set(Some(Instant::now()));
    source
}

pub(crate) fn stop_vsync(stop: Arc<AtomicBool>, coordinator: &DrawCoordinator) {
    // Joining here would deadlock a worker sending a synchronous window message.
    stop.store(true, Ordering::Release);
    coordinator.fast_frame_wake.request();
}

pub(crate) fn new_request(hwnd: HWND, coordinator: &DrawCoordinator) -> Arc<FrameRequest> {
    Arc::new(FrameRequest::with_hwnd(
        hwnd,
        coordinator.fast_frame_wake.clone(),
    ))
}

pub(crate) fn frame_waker(window: &WindowsWindow) -> Option<Rc<dyn Fn()>> {
    let request = window.state.fast_frame_request.clone();
    Some(Rc::new(move || request.request()))
}

pub(crate) fn schedule_frame(window: &WindowsWindow) {
    if window.state.fast_teardown.destroyed() {
        return;
    }
    window.state.fast_frame_request.request();
}

pub(crate) fn on_input(
    window: &WindowsWindow,
    mut callback: Box<dyn FnMut(PlatformInput) -> DispatchEventResult>,
) {
    #[cfg(test)]
    let hwnd = gpui::PlatformWindow::get_raw_handle(window).0 as usize;
    let request = window.state.fast_frame_request.clone();
    window
        .state
        .callbacks
        .input
        .set(Some(Box::new(move |event| {
            #[cfg(test)]
            crate::fast::native_tests::input(hwnd);
            let result = callback(event);
            request.resume_deferred();
            result
        })));
}

pub(crate) fn on_visibility_change(
    window: &WindowsWindow,
    mut callback: Box<dyn FnMut(WindowVisibility)>,
) -> Box<dyn FnMut(WindowVisibility)> {
    let request = window.state.fast_frame_request.clone();
    Box::new(move |visibility| {
        callback(visibility);
        if visibility == WindowVisibility::Visible {
            request.resume_deferred();
        }
    })
}

pub(crate) fn defer_draw(window: &WindowsWindowInner, handle: HWND) {
    // Validate nested paints now and retry at VSync instead of spinning a modal message loop.
    validate_current_paint(handle);
    window.state.fast_frame_request.request();
}

pub(crate) fn validate_current_paint(handle: HWND) {
    // Retire only the current paint, before callbacks can request another one.
    // A trailing ValidateRect would also erase a concurrent worker invalidation.
    unsafe {
        ValidateRect(Some(handle), None).ok().log_err();
    }
}

/// Keeps Direct Manipulation updating while a touchpad gesture may be in progress.
pub(crate) struct ManipulationFrames {
    request: Arc<FrameRequest>,
    contact_at: Cell<Option<Instant>>,
}

impl ManipulationFrames {
    pub(crate) fn new(request: Arc<FrameRequest>) -> Self {
        Self {
            request,
            contact_at: Cell::new(None),
        }
    }

    pub(crate) fn contact(&self) {
        self.contact_at.set(Some(Instant::now()));
        self.request.request();
    }
}

pub(crate) fn update_manipulation(handler: &DirectManipulationHandler) {
    let frames = &handler.fast_manipulation;
    unsafe {
        handler.update_manager.Update(None).log_err();
        let running = handler.viewport.GetStatus().is_ok_and(|status| {
            status == DIRECTMANIPULATION_RUNNING || status == DIRECTMANIPULATION_INERTIA
        });
        if running {
            frames.contact_at.set(None);
        }
        // Direct Manipulation consumes a contact's pointer messages, so until the gesture
        // starts nothing else requests the frames that run Update.
        let contact = frames
            .contact_at
            .get()
            .is_some_and(|at| at.elapsed() < CONTACT_POLL);
        if running || contact {
            frames.request.request();
        } else {
            frames.contact_at.set(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FrameRequest, FrameWake};
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    #[test]
    fn window_registration_schedules_initial_frame() {
        for (requested, consumed) in [(false, false), (true, false), (true, true)] {
            let wake = Arc::new(FrameWake::default());
            let request = FrameRequest::new(wake.clone());
            if requested {
                request.request();
                assert!(wake.wait(&AtomicBool::new(false), true));
            }
            if consumed {
                assert!(request.take());
            }
            request.start();
            assert!(*wake.pending.lock());
            assert!(wake.wait(&AtomicBool::new(false), true));
            assert!(request.take());
            assert!(!request.take());
            assert!(!*wake.pending.lock());
        }
    }

    #[test]
    fn requests_coalesce_without_invalidating_other_windows() {
        let wake = Arc::new(FrameWake::default());
        let first = FrameRequest::new(wake.clone());
        let second = FrameRequest::new(wake.clone());
        first.request();
        first.request();
        assert!(first.take());
        assert!(!first.take());
        assert!(!second.take());
        assert!(wake.wait(&AtomicBool::new(false), true));
        assert!(!*wake.pending.lock());
    }

    #[test]
    fn stop_wakes_a_sleeping_worker() {
        let wake = Arc::new(FrameWake::default());
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let worker = {
            let wake = wake.clone();
            let stop = stop.clone();
            thread::spawn(move || {
                tx.send(wake.wait(&stop, true)).unwrap();
            })
        };
        assert!(matches!(
            rx.recv_timeout(Duration::from_millis(20)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        stop.store(true, Ordering::Release);
        wake.request();
        assert!(!rx.recv_timeout(Duration::from_secs(2)).unwrap());
        worker.join().unwrap();
    }

    #[test]
    fn replacement_worker_cannot_consume_the_old_workers_stop() {
        let wake = Arc::new(FrameWake::default());
        let old_stop = Arc::new(AtomicBool::new(false));
        let new_stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let workers = [(true, old_stop.clone()), (false, new_stop)].map(|(old, stop)| {
            let wake = wake.clone();
            let tx = tx.clone();
            thread::spawn(move || {
                tx.send((old, wake.wait(&stop, true))).unwrap();
            })
        });
        old_stop.store(true, Ordering::Release);
        wake.request();
        let mut results = [
            rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        ];
        results.sort_by_key(|(old, _)| *old);
        assert_eq!(results, [(false, true), (true, false)]);
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn a_request_after_a_hidden_first_frame_wakes_the_worker() {
        let wake = Arc::new(FrameWake::default());
        let request = FrameRequest::new(wake.clone());
        request.start();
        assert!(wake.wait(&AtomicBool::new(false), true));
        // The first sweep ran before ShowWindow. The next input must wake VSync.
        super::discard_request(&request);
        assert!(!*wake.pending.lock());
        request.request();
        assert!(
            *wake.pending.lock(),
            "the first window needs no second window to repaint"
        );
        assert!(request.take());
        assert!(!request.take());
    }

    #[test]
    fn discard_clears_pending_so_subsequent_request_wakes_worker() {
        let wake = Arc::new(FrameWake::default());
        let request = FrameRequest::new(wake.clone());

        request.request();
        assert!(wake.wait(&AtomicBool::new(false), true));
        assert!(!*wake.pending.lock());

        assert!(request.discard());
        assert!(!request.discard());
        assert!(!*wake.pending.lock());

        request.request();
        assert!(
            *wake.pending.lock(),
            "request() after discard() must wake the VSync worker"
        );
        assert!(wake.wait(&AtomicBool::new(false), true));
        assert!(request.take());
        assert!(!request.take());
    }

    #[test]
    fn take_delivers_deferred_request_once_presentable() {
        let wake = Arc::new(FrameWake::default());
        let request = FrameRequest::new(wake.clone());

        request.request();
        assert!(wake.wait(&AtomicBool::new(false), true));
        assert!(request.discard());
        assert!(!*wake.pending.lock());

        assert!(
            request.take(),
            "take() must deliver a deferred frame once the window becomes presentable"
        );
        assert!(!request.take());
    }

    #[test]
    fn resume_deferred_wakes_worker_and_ignores_idle_or_already_pending() {
        let wake = Arc::new(FrameWake::default());
        let request = FrameRequest::new(wake.clone());

        // Idle window: resume_deferred is a no-op and must not wake the worker.
        request.resume_deferred();
        assert!(!*wake.pending.lock());
        assert!(!request.take());

        // Deferred window: resume_deferred moves DEFERRED -> PENDING and wakes the worker.
        request.request();
        assert!(wake.wait(&AtomicBool::new(false), true));
        assert!(request.discard());
        assert!(!*wake.pending.lock());

        request.resume_deferred();
        assert!(
            *wake.pending.lock(),
            "resume_deferred() must wake the worker when a request was deferred"
        );
        assert!(wake.wait(&AtomicBool::new(false), true));
        assert!(request.take());
        assert!(!request.take());

        // Both DEFERRED and PENDING set: resume_deferred clears DEFERRED without double-waking.
        request.request();
        assert!(wake.wait(&AtomicBool::new(false), true));
        assert!(request.discard());
        request.request();
        assert!(wake.wait(&AtomicBool::new(false), true));
        assert!(!*wake.pending.lock());

        request.resume_deferred();
        assert!(
            !*wake.pending.lock(),
            "resume_deferred() must not wake again when PENDING is already armed"
        );
        assert!(request.take());
        assert!(!request.take());
    }

    #[test]
    fn deferred_poll_wakes_bounded_while_idle_sleeps_indefinitely() {
        let wake = Arc::new(FrameWake::default());
        let stop = Arc::new(AtomicBool::new(false));

        // Without deferred work, the worker does not wake spontaneously.
        let (tx, rx) = mpsc::channel();
        let idle_worker = {
            let wake = wake.clone();
            let stop = stop.clone();
            thread::spawn(move || {
                tx.send(wake.wait_inner(&stop, true, false)).unwrap();
            })
        };
        assert!(matches!(
            rx.recv_timeout(Duration::from_millis(80)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        stop.store(true, Ordering::Release);
        wake.request();
        assert!(!rx.recv_timeout(Duration::from_secs(2)).unwrap());
        idle_worker.join().unwrap();

        // With deferred work, wait_inner wakes on the bounded poll interval.
        let wake = Arc::new(FrameWake::default());
        let stop = Arc::new(AtomicBool::new(false));
        let started = std::time::Instant::now();
        assert!(wake.wait_inner(&stop, true, true));
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "deferred poll wait should wake within its bounded timeout"
        );
    }
}
