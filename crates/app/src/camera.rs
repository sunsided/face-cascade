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
    /// Shrinks the frame by a whole factor so that it is at most `max_width` pixels wide.
    ///
    /// Each output pixel is the average of a `factor` x `factor` block, so nothing
    /// aliases. A 3000 pixel wide camera frame is far more than detection needs:
    /// the detector shrinks it anyway to reach its 24 pixel window, and every
    /// full-size copy and texture upload along the way costs more than the search.
    pub fn shrink_to(&mut self, max_width: usize) {
        let factor = self.width.div_ceil(max_width.max(1));

        if factor <= 1 {
            return;
        }

        let (width, height) = (self.width / factor, self.height / factor);
        let mut rgba = Vec::with_capacity(width * height * 4);

        for y in 0..height {
            for x in 0..width {
                rgba.extend_from_slice(&self.block_mean(x * factor, y * factor, factor));
            }
        }

        *self = Self {
            width,
            height,
            rgba,
        };
    }

    /// Mean color of the `size` x `size` block whose top-left pixel is `(x, y)`.
    fn block_mean(&self, x: usize, y: usize, size: usize) -> [u8; 4] {
        let mut sums = [0u32; 4];

        for row in y..y + size {
            let start = (row * self.width + x) * 4;

            for pixel in self.rgba[start..start + size * 4].as_chunks::<4>().0 {
                for (sum, &value) in sums.iter_mut().zip(pixel) {
                    *sum += u32::from(value);
                }
            }
        }

        sums.map(|sum| (sum / (size * size) as u32) as u8)
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4x2 frame shrinks to 2x1 by averaging 2x2 blocks; a frame that already fits is untouched.
    #[test]
    fn shrinks_by_block_average() {
        let mut frame = Frame {
            width: 4,
            height: 2,
            rgba: [
                [0u8; 4], [20; 4], [100; 4], [100; 4], [40; 4], [60; 4], [100; 4], [100; 4],
            ]
            .concat(),
        };
        frame.shrink_to(2);

        assert_eq!((frame.width, frame.height), (2, 1));
        assert_eq!(frame.rgba, [[30u8; 4], [100; 4]].concat());

        frame.shrink_to(2);
        assert_eq!(frame.width, 2);
    }
}
