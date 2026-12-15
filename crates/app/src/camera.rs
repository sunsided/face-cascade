//! Camera access behind one interface for native builds and the browser.

#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(target_arch = "wasm32")]
mod web;

#[cfg(not(target_arch = "wasm32"))]
pub use native::Cameras;
#[cfg(target_arch = "wasm32")]
pub use web::Cameras;

/// One video frame as tightly packed RGBA.
#[derive(Debug, Clone, Default)]
pub struct Frame {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Row-major RGBA pixels, `width * height * 4` bytes.
    pub rgba: Vec<u8>,
}

impl Frame {
    /// Flips the frame left to right in place, for a mirror-like preview.
    pub fn mirror(&mut self) {
        let row_len = self.width * 4;

        if row_len == 0 {
            return;
        }

        for row in self.rgba.chunks_exact_mut(row_len) {
            for x in 0..self.width / 2 {
                let (left, right) = (x * 4, (self.width - 1 - x) * 4);

                for channel in 0..4 {
                    row.swap(left + channel, right + channel);
                }
            }
        }
    }
}

/// A camera the user can pick.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
    /// Stable identifier passed back to `Cameras::open`.
    pub id: String,
    /// Name to show in the user interface.
    pub label: String,
}
