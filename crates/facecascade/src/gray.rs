//! Owned 8-bit gray images and the few resampling operations the detector needs.

use core::fmt;

/// Error returned when a pixel buffer does not match the stated dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageError {
    /// Number of bytes the dimensions call for.
    pub expected: usize,
    /// Number of bytes that were supplied.
    pub actual: usize,
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "pixel buffer holds {} bytes, the dimensions need {}",
            self.actual, self.expected
        )
    }
}

impl core::error::Error for ImageError {}

/// An 8-bit gray image in row-major order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GrayImage {
    /// Width in pixels.
    width: usize,
    /// Height in pixels.
    height: usize,
    /// Row-major pixels; always `width * height` long.
    data: Vec<u8>,
}

impl GrayImage {
    /// Wraps a row-major gray buffer.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError`] if `data` is not exactly `width * height` bytes long.
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self, ImageError> {
        check_len(width * height, data.len())?;

        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Converts tightly packed RGBA pixels to gray with integer BT.601 weights.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError`] if `rgba` is not exactly `width * height * 4` bytes long.
    pub fn from_rgba(width: usize, height: usize, rgba: &[u8]) -> Result<Self, ImageError> {
        Self::from_packed(width, height, rgba, 4)
    }

    /// Converts tightly packed RGB pixels to gray with integer BT.601 weights.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError`] if `rgb` is not exactly `width * height * 3` bytes long.
    pub fn from_rgb(width: usize, height: usize, rgb: &[u8]) -> Result<Self, ImageError> {
        Self::from_packed(width, height, rgb, 3)
    }

    /// Shared implementation of the packed color conversions.
    fn from_packed(
        width: usize,
        height: usize,
        pixels: &[u8],
        channels: usize,
    ) -> Result<Self, ImageError> {
        check_len(width * height * channels, pixels.len())?;

        let data = pixels
            .chunks_exact(channels)
            .map(|p| luma(p[0], p[1], p[2]))
            .collect();

        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Row-major pixel data, `width * height` bytes.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Copies the rectangle at `(x, y)` with the given size, clipped to the image.
    #[must_use]
    pub fn crop(&self, x: usize, y: usize, width: usize, height: usize) -> Self {
        let x0 = x.min(self.width);
        let y0 = y.min(self.height);
        let w = width.min(self.width - x0);
        let h = height.min(self.height - y0);
        let mut data = Vec::with_capacity(w * h);

        for row in y0..y0 + h {
            let start = row * self.width + x0;
            data.extend_from_slice(&self.data[start..start + w]);
        }

        Self {
            width: w,
            height: h,
            data,
        }
    }

    /// Cuts a `width` x `height` image centered on `center` out of this one, turned by `roll_deg`.
    ///
    /// The cut is turned clockwise on screen, so content that is tilted clockwise by
    /// `roll_deg` comes out upright. Neighboring output pixels are `spacing` image pixels
    /// apart and sampled bilinearly; outside the image the border repeats.
    #[must_use]
    pub fn rotated(
        &self,
        center: (f32, f32),
        width: usize,
        height: usize,
        spacing: f32,
        roll_deg: f32,
    ) -> Self {
        if self.width == 0 || self.height == 0 {
            return Self::default();
        }

        let (sin, cos) = roll_deg.to_radians().sin_cos();
        let (max_x, max_y) = ((self.width - 1) as f32, (self.height - 1) as f32);
        let mut data = Vec::with_capacity(width * height);

        for row in 0..height {
            let v = (row as f32 + 0.5 - height as f32 / 2.0) * spacing;

            for column in 0..width {
                let u = (column as f32 + 0.5 - width as f32 / 2.0) * spacing;
                let x = (center.0 + u * cos - v * sin - 0.5).clamp(0.0, max_x);
                let y = (center.1 + u * sin + v * cos - 0.5).clamp(0.0, max_y);
                data.push(self.bilinear(x, y));
            }
        }

        Self {
            width,
            height,
            data,
        }
    }

    /// Bilinear sample at pixel-index coordinates that lie inside the image.
    fn bilinear(&self, x: f32, y: f32) -> u8 {
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let fx = ((x - x0 as f32) * 256.0) as u32;
        let fy = ((y - y0 as f32) * 256.0) as u32;
        let (top, bottom) = (y0 * self.width, y1 * self.width);
        let a = lerp(self.data[top + x0], self.data[top + x1], fx);
        let b = lerp(self.data[bottom + x0], self.data[bottom + x1], fx);

        ((a * (256 - fy) + b * fy + (1 << 15)) >> 16) as u8
    }

    /// Returns the image flipped left to right.
    #[must_use]
    pub fn mirrored(&self) -> Self {
        let mut data = self.data.clone();

        if self.width > 0 {
            data.chunks_exact_mut(self.width).for_each(<[u8]>::reverse);
        }

        Self {
            width: self.width,
            height: self.height,
            data,
        }
    }

    /// Halves both dimensions by averaging 2x2 blocks; odd trailing rows and columns are dropped.
    #[must_use]
    pub fn halved(&self) -> Self {
        let w = self.width / 2;
        let h = self.height / 2;
        let mut data = Vec::with_capacity(w * h);

        for y in 0..h {
            let top = &self.data[2 * y * self.width..];
            let bottom = &self.data[(2 * y + 1) * self.width..];

            for x in 0..w {
                let sum = u32::from(top[2 * x])
                    + u32::from(top[2 * x + 1])
                    + u32::from(bottom[2 * x])
                    + u32::from(bottom[2 * x + 1]);
                data.push(((sum + 2) / 4) as u8);
            }
        }

        Self {
            width: w,
            height: h,
            data,
        }
    }

    /// Resamples to `width` x `height` with bilinear interpolation, writing into `out`.
    ///
    /// Bilinear sampling aliases when shrinking by more than a factor of two, so
    /// callers should start from a [`GrayImage::halved`] copy for larger reductions,
    /// as [`GrayImage::shrunk`] does. `out` is reused to avoid allocations per frame.
    pub fn resize_into(&self, width: usize, height: usize, out: &mut GrayImage) {
        out.width = width;
        out.height = height;
        out.data.clear();
        out.data.reserve(width * height);

        if self.width == 0 || self.height == 0 {
            out.data.resize(width * height, 0);
            return;
        }

        let columns = axis_taps(self.width, width);
        let rows = axis_taps(self.height, height);

        for &(y0, y1, fy) in &rows {
            let top = &self.data[y0 * self.width..(y0 + 1) * self.width];
            let bottom = &self.data[y1 * self.width..(y1 + 1) * self.width];

            for &(x0, x1, fx) in &columns {
                let a = lerp(top[x0], top[x1], fx);
                let b = lerp(bottom[x0], bottom[x1], fx);
                out.data
                    .push(((a * (256 - fy) + b * fy + (1 << 15)) >> 16) as u8);
            }
        }
    }

    /// Returns a copy shrunk to `width` x `height` without visible aliasing.
    ///
    /// Halves the image while the remaining reduction is at least 2x, then
    /// finishes with bilinear interpolation.
    #[must_use]
    pub fn shrunk(&self, width: usize, height: usize) -> Self {
        let mut source = self.clone();

        while source.width >= 2 * width.max(1) && source.height >= 2 * height.max(1) {
            source = source.halved();
        }

        let mut out = Self::default();
        source.resize_into(width, height, &mut out);

        out
    }
}

/// Fails with [`ImageError`] unless a buffer has the expected length.
fn check_len(expected: usize, actual: usize) -> Result<(), ImageError> {
    if expected == actual {
        Ok(())
    } else {
        Err(ImageError { expected, actual })
    }
}

/// Integer BT.601 luma of one RGB pixel.
fn luma(r: u8, g: u8, b: u8) -> u8 {
    ((u32::from(r) * 77 + u32::from(g) * 150 + u32::from(b) * 29 + 128) >> 8) as u8
}

/// Blends two pixels with an 8-bit fraction; the result carries 8 fractional bits.
fn lerp(a: u8, b: u8, fraction: u32) -> u32 {
    u32::from(a) * (256 - fraction) + u32::from(b) * fraction
}

/// Source taps for resampling one axis from `from` to `to` samples.
///
/// Each entry is `(left index, right index, fraction in 0..=256)` for pixel-center
/// aligned bilinear interpolation, clamped at the borders.
fn axis_taps(from: usize, to: usize) -> Vec<(usize, usize, u32)> {
    let step = from as f32 / to.max(1) as f32;
    let last = from - 1;

    (0..to)
        .map(|i| {
            let position = ((i as f32 + 0.5) * step - 0.5).clamp(0.0, last as f32);
            let left = position as usize;
            let fraction = ((position - left as f32) * 256.0) as u32;

            (left, (left + 1).min(last), fraction)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wrong buffer length is reported instead of producing a broken image.
    #[test]
    fn rejects_wrong_length() {
        assert!(GrayImage::new(4, 4, vec![0; 15]).is_err());
        assert!(GrayImage::from_rgba(2, 2, &[0; 16]).is_ok());
    }

    /// Resizing a constant image keeps the constant, including at the borders.
    #[test]
    fn resize_keeps_constant() {
        let image = GrayImage::new(7, 5, vec![93; 35]).unwrap();
        let small = image.shrunk(3, 2);

        assert_eq!(small.data(), &[93; 6]);
    }

    /// Content on the axis pointing down-right comes out level after a 90 degree turn.
    #[test]
    fn rotation_levels_clockwise_tilt() {
        let mut data = vec![0; 25];
        data[4 * 5 + 2] = 200;
        let image = GrayImage::new(5, 5, data).unwrap();
        let level = image.rotated((2.5, 2.5), 5, 5, 1.0, 90.0);

        assert!(level.data()[2 * 5 + 4] > 195);
        assert_eq!(image.rotated((2.5, 2.5), 5, 5, 1.0, 0.0), image);
    }

    /// Mirroring twice is the identity and mirroring once swaps the columns.
    #[test]
    fn mirror_swaps_columns() {
        let image = GrayImage::new(3, 1, vec![1, 2, 3]).unwrap();

        assert_eq!(image.mirrored().data(), &[3, 2, 1]);
        assert_eq!(image.mirrored().mirrored(), image);
    }
}
