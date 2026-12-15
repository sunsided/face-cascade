//! A monotonic millisecond clock that works natively and in the browser.

/// Milliseconds since an arbitrary fixed point in the past.
#[cfg(not(target_arch = "wasm32"))]
pub fn now_ms() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;

    /// The instant of the first call, which all later calls are measured against.
    static START: OnceLock<Instant> = OnceLock::new();

    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

/// Milliseconds since the page started loading.
///
/// Browsers may round this to 0.1 ms or coarser to hinder timing attacks.
#[cfg(target_arch = "wasm32")]
pub fn now_ms() -> f64 {
    web_sys::window()
        .and_then(|window| window.performance())
        .map_or(0.0, |performance| performance.now())
}
