//! Cutting fixed-size training patches out of images.

use facecascade::GrayImage;

/// Side of a training patch and of the detection window, in pixels.
pub const WINDOW: usize = 24;

/// Number of pixels in a training patch.
pub const PATCH_LEN: usize = WINDOW * WINDOW;

/// Subsamples per output pixel and axis when cutting a patch.
const SUPERSAMPLE: usize = 4;

/// An image with half-size copies for alias-free sampling at any face size.
pub struct Mips {
    /// Index `i` holds the image at `1 / 2^i` scale. Never empty.
    levels: Vec<GrayImage>,
}

/// Where and how to cut a patch.
#[derive(Debug, Clone, Copy)]
pub struct Cut {
    /// Center x of the square in full-resolution image pixels.
    pub cx: f32,
    /// Center y of the square in full-resolution image pixels.
    pub cy: f32,
    /// Side of the square in full-resolution image pixels.
    pub side: f32,
    /// Rotation of the square in radians.
    pub angle: f32,
    /// Whether to flip the patch left to right.
    pub mirror: bool,
}

impl Mips {
    /// Builds the chain of half-size copies down to roughly 64 pixels.
    #[must_use]
    pub fn new(image: GrayImage) -> Self {
        let mut levels = vec![image];

        while levels.len() < 6
            && levels[levels.len() - 1]
                .width()
                .min(levels[levels.len() - 1].height())
                >= 128
        {
            let next = levels[levels.len() - 1].halved();
            levels.push(next);
        }

        Self { levels }
    }

    /// The full-resolution image.
    #[must_use]
    pub fn base(&self) -> &GrayImage {
        &self.levels[0]
    }

    /// Cuts a [`WINDOW`]-sized patch, appending its [`PATCH_LEN`] pixels to `out`.
    ///
    /// Each output pixel averages a 4x4 grid of bilinear taps. The taps are taken
    /// from the half-size copy at which they are about one pixel apart, so large
    /// faces are shrunk without aliasing. Pixels outside the image repeat the border.
    pub fn cut(&self, cut: &Cut, out: &mut Vec<u8>) {
        self.sample(cut, WINDOW, out);
    }

    /// Upright square of `side` image pixels around `(cx, cy)`, resampled to `pixels` squared.
    #[must_use]
    pub fn square(&self, cx: f32, cy: f32, side: f32, pixels: usize) -> GrayImage {
        let cut = Cut {
            cx,
            cy,
            side,
            angle: 0.0,
            mirror: false,
        };
        let mut data = Vec::with_capacity(pixels * pixels);
        self.sample(&cut, pixels, &mut data);

        GrayImage::new(pixels, pixels, data).expect("sampling yields pixels * pixels bytes")
    }

    /// Resamples the square described by `cut` to `pixels` x `pixels`, appending them to `out`.
    fn sample(&self, cut: &Cut, pixels: usize, out: &mut Vec<u8>) {
        let taps = (pixels * SUPERSAMPLE) as f32;
        let level = ((cut.side / taps).log2().floor().max(0.0) as usize).min(self.levels.len() - 1);
        let image = &self.levels[level];
        let shrink = 1.0 / (1u32 << level) as f32;
        let (sin, cos) = cut.angle.sin_cos();

        for row in 0..pixels {
            for column in 0..pixels {
                let mut sum = 0.0;

                for sub in 0..SUPERSAMPLE * SUPERSAMPLE {
                    let u = ((column * SUPERSAMPLE + sub % SUPERSAMPLE) as f32 + 0.5) / taps - 0.5;
                    let v = ((row * SUPERSAMPLE + sub / SUPERSAMPLE) as f32 + 0.5) / taps - 0.5;
                    let u = if cut.mirror { -u } else { u } * cut.side;
                    let v = v * cut.side;
                    let x = (cut.cx + u * cos - v * sin) * shrink - 0.5;
                    let y = (cut.cy + u * sin + v * cos) * shrink - 0.5;
                    sum += bilinear(image, x, y);
                }

                out.push((sum / (SUPERSAMPLE * SUPERSAMPLE) as f32).round() as u8);
            }
        }
    }
}

/// Bilinear sample at pixel-center coordinates, repeating the border.
fn bilinear(image: &GrayImage, x: f32, y: f32) -> f32 {
    let max_x = (image.width() - 1) as f32;
    let max_y = (image.height() - 1) as f32;
    let x = x.clamp(0.0, max_x);
    let y = y.clamp(0.0, max_y);
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = (
        (x0 + 1).min(image.width() - 1),
        (y0 + 1).min(image.height() - 1),
    );
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let at = |px: usize, py: usize| f32::from(image.data()[py * image.width() + px]);
    let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
    let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;

    top * (1.0 - fy) + bottom * fy
}

/// Flips a [`PATCH_LEN`]-pixel patch left to right, appending the result to `out`.
pub fn mirror_patch(patch: &[u8], out: &mut Vec<u8>) {
    for row in patch.as_chunks::<WINDOW>().0 {
        out.extend(row.iter().rev());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A horizontal ramp is reproduced at patch resolution and flips when mirrored.
    #[test]
    fn cuts_ramp() {
        let data: Vec<u8> = (0..96 * 96).map(|i| (i % 96 * 2) as u8).collect();
        let mips = Mips::new(GrayImage::new(96, 96, data).unwrap());
        let cut = Cut {
            cx: 48.0,
            cy: 48.0,
            side: 96.0,
            angle: 0.0,
            mirror: false,
        };
        let (mut plain, mut flipped, mut mirrored) = (Vec::new(), Vec::new(), Vec::new());

        mips.cut(&cut, &mut plain);
        mips.cut(
            &Cut {
                mirror: true,
                ..cut
            },
            &mut flipped,
        );
        mirror_patch(&plain, &mut mirrored);

        assert_eq!(plain.len(), PATCH_LEN);
        assert!(plain[0] < 10 && plain[WINDOW - 1] > 175);
        assert_eq!(flipped, mirrored);
    }
}
