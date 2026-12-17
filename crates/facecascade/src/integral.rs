//! Summed-area tables for constant-time rectangle sums and window statistics.

use crate::gray::GrayImage;

/// Lower bound on the window standard deviation, in gray levels.
///
/// Flat windows (walls, blown-out highlights) would otherwise turn sensor noise
/// into full-strength features after contrast normalization.
const MIN_SIGMA: u16 = 2;

/// Number of orientation bins the gradient is split into.
pub const ORIENTATIONS: usize = 6;

/// Number of feature channels: gray, gradient magnitude and one per orientation bin.
pub const CHANNELS: usize = 2 + ORIENTATIONS;

/// Index of the gray channel.
pub const GRAY: u8 = 0;

/// Index of the gradient magnitude channel. Orientation bin `k` is channel `MAGNITUDE + 1 + k`.
pub const MAGNITUDE: u8 = 1;

/// Memory layout of the tables of an [`Integral`], which compiled features depend on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Table entries per row: the image width plus one.
    pub stride: usize,
    /// Table entries per channel: `stride * (height + 1)`.
    pub plane: usize,
}

impl Layout {
    /// Layout of the tables for an image of the given size.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            stride: width + 1,
            plane: (width + 1) * (height + 1),
        }
    }
}

/// Summed-area tables of the feature channels of an image.
///
/// There is one table per channel (see [`CHANNELS`]): the gray image, its
/// gradient magnitude, and the magnitude split by gradient orientation into
/// [`ORIENTATIONS`] bins of 30 degrees. Orientation is unsigned, so an edge counts
/// the same whether it goes from dark to bright or the other way. A further table
/// of squared gray values serves the contrast normalization.
///
/// Every table has one extra row and column of zeros at the top and left, so the
/// sum over the pixel rectangle `[x0, x1) x [y0, y1)` is
/// `t[y1][x1] - t[y0][x1] - t[y1][x0] + t[y0][x0]`. Entries wrap modulo 2^32; the
/// wrapping differences are still exact as long as a single window sum fits in a
/// `u32`, which holds for every window up to 257x257 pixels.
#[derive(Debug, Clone, Default)]
pub struct Integral {
    /// Width of the source image in pixels.
    width: usize,
    /// Height of the source image in pixels.
    height: usize,
    /// The channel tables back to back, [`Layout::plane`] entries each.
    sum: Vec<u32>,
    /// Table of squared gray values, one plane.
    sq: Vec<u32>,
}

/// Channel values of one pixel: gray, gradient magnitude and the magnitude in its orientation bin.
fn channel_values(image: &GrayImage, x: usize, y: usize) -> [u32; CHANNELS] {
    let (width, height) = (image.width(), image.height());
    let at = |px: usize, py: usize| i32::from(image.data()[py * width + px]);
    let gx = at((x + 1).min(width - 1), y) - at(x.saturating_sub(1), y);
    let gy = at(x, (y + 1).min(height - 1)) - at(x, y.saturating_sub(1));
    let (long, short) = (gx.abs().max(gy.abs()), gx.abs().min(gy.abs()));
    let magnitude = (long + short / 2) as u32;

    let mut values = [0; CHANNELS];
    values[usize::from(GRAY)] = at(x, y) as u32;
    values[usize::from(MAGNITUDE)] = magnitude;
    values[usize::from(MAGNITUDE) + 1 + orientation_bin(gx, gy)] = magnitude;

    values
}

/// Orientation bin of a gradient, in `0..ORIENTATIONS`.
///
/// The gradient is first flipped into the upper half plane, which makes the
/// orientation unsigned. Its angle in `[0, 180)` degrees is then compared against
/// the bin boundaries at multiples of 30 degrees with cross products in fixed
/// point, which avoids an arctangent per pixel.
fn orientation_bin(gx: i32, gy: i32) -> usize {
    /// Cosine and sine of the bin boundaries at 30, 60, 90, 120 and 150 degrees, times 256.
    const BOUNDARIES: [(i32, i32); ORIENTATIONS - 1] =
        [(222, 128), (128, 222), (0, 256), (-128, 222), (-222, 128)];

    let (gx, gy) = if gy < 0 || (gy == 0 && gx < 0) {
        (-gx, -gy)
    } else {
        (gx, gy)
    };

    BOUNDARIES
        .iter()
        .filter(|&&(cos, sin)| cos * gy - sin * gx >= 0)
        .count()
}

impl Integral {
    /// Builds the tables for `image`.
    #[must_use]
    pub fn new(image: &GrayImage) -> Self {
        let mut integral = Self::default();
        integral.rebuild(image);

        integral
    }

    /// Recomputes the tables for `image`, reusing the existing allocations.
    pub fn rebuild(&mut self, image: &GrayImage) {
        let layout = Layout::new(image.width(), image.height());

        self.width = image.width();
        self.height = image.height();
        self.sum.clear();
        self.sum.resize(layout.plane * CHANNELS, 0);
        self.sq.clear();
        self.sq.resize(layout.plane, 0);

        for y in 0..image.height() {
            self.accumulate_row(image, y, layout);
        }
    }

    /// Fills table row `y + 1` of every channel from image row `y` and the table row above.
    fn accumulate_row(&mut self, image: &GrayImage, y: usize, layout: Layout) {
        let base = (y + 1) * layout.stride;
        let mut row_sums = [0u32; CHANNELS];
        let mut row_sq = 0u32;

        for x in 0..image.width() {
            let values = channel_values(image, x, y);
            let here = base + x + 1;
            let above = here - layout.stride;
            row_sq += values[0] * values[0];
            self.sq[here] = self.sq[above].wrapping_add(row_sq);

            for (channel, value) in values.iter().enumerate() {
                let offset = channel * layout.plane;
                row_sums[channel] += value;
                self.sum[offset + here] = self.sum[offset + above].wrapping_add(row_sums[channel]);
            }
        }
    }

    /// Width of the source image in pixels.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height of the source image in pixels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Number of table entries per row, which is the image width plus one.
    #[must_use]
    pub fn stride(&self) -> usize {
        self.width + 1
    }

    /// The memory layout of the tables.
    #[must_use]
    pub fn layout(&self) -> Layout {
        Layout::new(self.width, self.height)
    }

    /// All channel tables back to back, each in row-major order (see [`Layout`]).
    #[must_use]
    pub fn sums(&self) -> &[u32] {
        &self.sum
    }

    /// Table index of the window whose top-left pixel is `(x, y)`.
    #[must_use]
    pub fn origin(&self, x: usize, y: usize) -> usize {
        y * self.stride() + x
    }

    /// Reciprocal standard deviation of the square window of side `window` at table index `origin`.
    ///
    /// The deviation is clamped from below (see `MIN_SIGMA`), so the result is
    /// always finite. Multiplying a difference of mean intensities by it makes
    /// features invariant to contrast and brightness.
    ///
    /// # Panics
    ///
    /// Panics if the window reaches outside the image.
    #[must_use]
    pub fn inv_sigma(&self, origin: usize, window: usize) -> f32 {
        let down = origin + window * self.stride();
        let area = (window * window) as f32;
        let mean = corner_sum(&self.sum, origin, down, window) as f32 / area;
        let mean_sq = corner_sum(&self.sq, origin, down, window) as f32 / area;
        let variance = mean_sq - mean * mean;

        1.0 / variance.max(f32::from(MIN_SIGMA * MIN_SIGMA)).sqrt()
    }

    /// Integer counterpart of [`Integral::inv_sigma`]: `2^31 / σ`, rounded down.
    ///
    /// The variance is computed exactly as `n·Σx² − (Σx)²` over the `n` pixels of
    /// the window, and the deviation is clamped at `MIN_SIGMA` as in the float
    /// path. The result lies in `2^31 / 127.5 ..= 2^30`.
    ///
    /// # Panics
    ///
    /// Panics if the window reaches outside the image or is larger than
    /// [`MAX_WINDOW`](crate::MAX_WINDOW).
    #[must_use]
    pub fn norm(&self, origin: usize, window: usize) -> i32 {
        let down = origin + window * self.stride();
        let n = (window * window) as u64;
        let sum = u64::from(corner_sum(&self.sum, origin, down, window));
        let square = u64::from(corner_sum(&self.sq, origin, down, window));
        let variance = n * square - sum * sum;
        // floor(2^11 n σ), at least 2^11 n MIN_SIGMA; the shifts fit u64 up to MAX_WINDOW.
        let scaled = (variance << 22)
            .isqrt()
            .max((u64::from(MIN_SIGMA) * n) << 11);

        i32::try_from((n << 42) / scaled)
            .expect("σ is at least MIN_SIGMA, so the norm is at most 2^30")
    }
}

/// Sum over a window from its top-left (`origin`) and bottom-left (`down`) table indices.
fn corner_sum(table: &[u32], origin: usize, down: usize, window: usize) -> u32 {
    table[down + window]
        .wrapping_sub(table[origin + window])
        .wrapping_sub(table[down])
        .wrapping_add(table[origin])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The full-image window sum equals the plain pixel sum.
    #[test]
    fn full_sum_matches() {
        let data: Vec<u8> = (0..36).map(|i| (i * 7 % 251) as u8).collect();
        let expected: u32 = data.iter().map(|&p| u32::from(p)).sum();
        let integral = Integral::new(&GrayImage::new(6, 6, data).unwrap());

        assert_eq!(corner_sum(integral.sums(), 0, 6 * 7, 6), expected);
        assert_eq!(integral.sums().len(), CHANNELS * 49);
    }

    /// Horizontal, diagonal and vertical gradients land in the expected orientation bins, signs ignored.
    #[test]
    fn orientation_bins() {
        assert_eq!(orientation_bin(10, 0), 0);
        assert_eq!(orientation_bin(-10, 0), 0);
        assert_eq!(orientation_bin(10, 10), 1);
        assert_eq!(orientation_bin(0, 10), 3);
        assert_eq!(orientation_bin(0, -10), 3);
        assert_eq!(orientation_bin(-10, 10), 4);
        assert_eq!(orientation_bin(-10, 1), 5);
    }

    /// A flat window hits the deviation floor instead of dividing by zero.
    #[test]
    fn flat_window_is_clamped() {
        let integral = Integral::new(&GrayImage::new(8, 8, vec![200; 64]).unwrap());

        assert!((integral.inv_sigma(0, 8) - 1.0 / f32::from(MIN_SIGMA)).abs() < 1e-6);
        assert_eq!(integral.norm(0, 8), 1 << 30);
    }

    /// The integer norm matches `2^31 / σ` of a textured window.
    #[test]
    fn norm_matches_float() {
        let data: Vec<u8> = (0..64).map(|i| (i * 37 % 251) as u8).collect();
        let integral = Integral::new(&GrayImage::new(8, 8, data).unwrap());
        let expected = 2f32.powi(31) * integral.inv_sigma(0, 8);

        assert!((integral.norm(0, 8) as f32 / expected - 1.0).abs() < 1e-5);
    }
}
