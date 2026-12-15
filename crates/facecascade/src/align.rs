//! Sub-pixel alignment of a face with its image in the previous frame.
//!
//! Detector and pose estimator judge every frame on its own, so their small errors
//! change from frame to frame and the box trembles. How far the face *moved* can be
//! measured far more precisely by registering the two images: this module does it with
//! the Gauss-Newton method of Lucas and Kanade, for shift, size and roll.

use crate::gray::GrayImage;

/// Side of the compared patches in pixels.
const SIDE: usize = 32;

/// Samples per patch pixel and axis, against aliasing on large faces; a power of two.
const SUPERSAMPLE: usize = 2;

/// Number of fitted parameters: shift x, shift y, size and roll.
const PARAMETERS: usize = 4;

/// Upper bound on Gauss-Newton steps.
const MAX_STEPS: usize = 12;

/// Steps stop once the correction is smaller than this, in face sizes.
const CONVERGED: f32 = 1e-4;

/// Correlation of the aligned patches below which the alignment is not trusted.
const MIN_CORRELATION: f32 = 0.85;

/// Largest total shift that is believed, in face sizes.
const MAX_SHIFT: f32 = 0.3;

/// Standard deviation of the weight window in patch sides; fades out the background.
const WINDOW_SIGMA: f32 = 0.25;

/// Position, size and roll of a face box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    /// Center of the box in image pixels.
    pub center: (f32, f32),
    /// Side of the box in image pixels.
    pub size: f32,
    /// In-plane rotation in degrees, clockwise on screen.
    pub roll_deg: f32,
}

impl Placement {
    /// The placement that shows what this one shows at offsets `-correction`.
    ///
    /// The correction is (shift x, shift y, relative size, roll in radians), with the
    /// shift in box sides along the box axes.
    fn corrected(self, correction: [f32; PARAMETERS]) -> Self {
        let [dx, dy, growth, turn] = correction;
        let (sin, cos) = self.roll_deg.to_radians().sin_cos();

        Self {
            center: (
                self.center.0 - (dx * cos - dy * sin) * self.size,
                self.center.1 - (dx * sin + dy * cos) * self.size,
            ),
            size: self.size * (1.0 - growth),
            roll_deg: self.roll_deg - turn.to_degrees(),
        }
    }
}

/// Remembered appearance of a face, prepared for aligning later frames with it.
#[derive(Debug, Clone)]
pub struct Template {
    /// Contrast-normalized pixels.
    pixels: Vec<f32>,
    /// Weighted derivative of every pixel with respect to the parameters.
    slopes: Vec<[f32; PARAMETERS]>,
    /// Inverse of the Gauss-Newton normal matrix.
    inverse: [[f32; PARAMETERS]; PARAMETERS],
}

impl Template {
    /// Remembers the face at `placement`, or returns `None` if it has too little texture.
    pub fn new(image: &GrayImage, placement: &Placement) -> Option<Self> {
        let pixels = normalized_patch(image, placement);
        let slopes: Vec<[f32; PARAMETERS]> = (0..SIDE * SIDE)
            .map(|index| slopes_at(&pixels, index))
            .collect();
        let mut normal = [[0.0; PARAMETERS]; PARAMETERS];

        for (index, slope) in slopes.iter().enumerate() {
            let weight = weight_at(index);

            for (row, a) in normal.iter_mut().zip(slope) {
                for (entry, b) in row.iter_mut().zip(slope) {
                    *entry += weight * a * b;
                }
            }
        }

        let inverse = invert(normal)?;
        let slopes = slopes
            .iter()
            .enumerate()
            .map(|(index, slope)| slope.map(|s| s * weight_at(index)))
            .collect();

        Some(Self {
            pixels,
            slopes,
            inverse,
        })
    }

    /// Finds the remembered face in `image`, starting from `guess`.
    ///
    /// Returns `None` if the face is not close enough to the guess or looks too different.
    pub fn align(&self, image: &GrayImage, guess: Placement) -> Option<Placement> {
        let mut placement = guess;

        for _ in 0..MAX_STEPS {
            let current = normalized_patch(image, &placement);
            let correction = self.correction(&current);
            placement = placement.corrected(correction);

            if correction.iter().all(|c| c.abs() < CONVERGED) {
                break;
            }
        }

        let moved =
            (placement.center.0 - guess.center.0).hypot(placement.center.1 - guess.center.1);
        let found = moved < MAX_SHIFT * guess.size
            && self.correlation(&normalized_patch(image, &placement)) > MIN_CORRELATION;

        found.then_some(placement)
    }

    /// One Gauss-Newton step: the parameters that best explain the difference to `current`.
    fn correction(&self, current: &[f32]) -> [f32; PARAMETERS] {
        let mut gradient = [0.0; PARAMETERS];

        for ((slope, pixel), now) in self.slopes.iter().zip(&self.pixels).zip(current) {
            for (sum, s) in gradient.iter_mut().zip(slope) {
                *sum += s * (now - pixel);
            }
        }

        self.inverse
            .map(|row| row.iter().zip(gradient).map(|(a, b)| a * b).sum())
    }

    /// Weighted correlation of the remembered patch with `current`, at most one.
    fn correlation(&self, current: &[f32]) -> f32 {
        let (mut product, mut own, mut other) = (0.0, 0.0, 0.0);

        for (index, (a, b)) in self.pixels.iter().zip(current).enumerate() {
            let weight = weight_at(index);
            product += weight * a * b;
            own += weight * a * a;
            other += weight * b * b;
        }

        product / (own * other).sqrt().max(f32::EPSILON)
    }
}

/// Offset of a patch pixel from the patch center, in patch sides.
fn offset_at(index: usize) -> (f32, f32) {
    let along = |i: usize| (i as f32 + 0.5) / SIDE as f32 - 0.5;

    (along(index % SIDE), along(index / SIDE))
}

/// Weight of a patch pixel: high in the middle of the face, low toward the background.
fn weight_at(index: usize) -> f32 {
    let (u, v) = offset_at(index);

    (-(u * u + v * v) / (2.0 * WINDOW_SIGMA * WINDOW_SIGMA)).exp()
}

/// Change of a pixel per unit of shift x, shift y, size and roll.
fn slopes_at(pixels: &[f32], index: usize) -> [f32; PARAMETERS] {
    let (x, y) = (index % SIDE, index / SIDE);
    let at = |x: usize, y: usize| pixels[y * SIDE + x];
    let slope = |low: f32, high: f32, steps: usize| (high - low) * SIDE as f32 / steps as f32;
    let (left, right) = (x.saturating_sub(1), (x + 1).min(SIDE - 1));
    let (above, below) = (y.saturating_sub(1), (y + 1).min(SIDE - 1));
    let across = slope(at(left, y), at(right, y), right - left);
    let down = slope(at(x, above), at(x, below), below - above);
    let (u, v) = offset_at(index);

    [across, down, across * u + down * v, down * u - across * v]
}

/// Cuts the face at `placement` and normalizes it to zero mean and unit variance.
///
/// Mean and variance are weighted like the pixels, so that the background has little say.
fn normalized_patch(image: &GrayImage, placement: &Placement) -> Vec<f32> {
    let samples = SIDE * SUPERSAMPLE;
    let spacing = placement.size.max(1.0) / samples as f32;
    let patch = image
        .rotated(
            placement.center,
            samples,
            samples,
            spacing,
            placement.roll_deg,
        )
        .shrunk(SIDE, SIDE);
    let (mut total, mut sum, mut squares) = (0.0, 0.0, 0.0);

    for (index, &pixel) in patch.data().iter().enumerate() {
        let (weight, value) = (weight_at(index), f32::from(pixel));
        total += weight;
        sum += weight * value;
        squares += weight * value * value;
    }

    let mean = sum / total;
    let scale = 1.0 / (squares / total - mean * mean).max(1.0).sqrt();

    patch
        .data()
        .iter()
        .map(|&pixel| (f32::from(pixel) - mean) * scale)
        .collect()
}

/// Inverts a symmetric positive definite matrix by Gauss-Jordan elimination.
///
/// Returns `None` if it is singular, which means the image has too little texture.
fn invert(mut matrix: [[f32; PARAMETERS]; PARAMETERS]) -> Option<[[f32; PARAMETERS]; PARAMETERS]> {
    let mut inverse = [[0.0; PARAMETERS]; PARAMETERS];

    for (index, row) in inverse.iter_mut().enumerate() {
        row[index] = 1.0;
    }

    for pivot in 0..PARAMETERS {
        let divisor = matrix[pivot][pivot];

        if divisor < 1e-3 {
            return None;
        }

        for column in 0..PARAMETERS {
            matrix[pivot][column] /= divisor;
            inverse[pivot][column] /= divisor;
        }

        let (pivot_row, pivot_inverse) = (matrix[pivot], inverse[pivot]);

        for row in (0..PARAMETERS).filter(|&row| row != pivot) {
            let factor = matrix[row][pivot];

            for column in 0..PARAMETERS {
                matrix[row][column] -= factor * pivot_row[column];
                inverse[row][column] -= factor * pivot_inverse[column];
            }
        }
    }

    Some(inverse)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth image with texture in all directions.
    fn textured() -> GrayImage {
        let data = (0..200 * 200).map(|i| {
            let (x, y) = ((i % 200) as f32, (i / 200) as f32);
            (128.0 + 50.0 * (x * 0.11).sin() + 50.0 * (y * 0.09 + x * 0.03).cos()) as u8
        });

        GrayImage::new(200, 200, data.collect()).unwrap()
    }

    /// Starting a few pixels, percent and degrees off, the original placement is recovered.
    #[test]
    fn recovers_placement() {
        let image = textured();
        let truth = Placement {
            center: (100.0, 95.0),
            size: 80.0,
            roll_deg: 20.0,
        };
        let off = Placement {
            center: (103.0, 92.5),
            size: 83.0,
            roll_deg: 23.0,
        };
        let found = Template::new(&image, &truth)
            .unwrap()
            .align(&image, off)
            .unwrap();

        assert!((found.center.0 - 100.0).abs() < 0.2, "{found:?}");
        assert!((found.center.1 - 95.0).abs() < 0.2, "{found:?}");
        assert!((found.size - 80.0).abs() < 0.3, "{found:?}");
        assert!((found.roll_deg - 20.0).abs() < 0.3, "{found:?}");
    }

    /// A flat image has nothing to align.
    #[test]
    fn refuses_flat_image() {
        let image = GrayImage::new(50, 50, vec![90; 2500]).unwrap();
        let placement = Placement {
            center: (25.0, 25.0),
            size: 30.0,
            roll_deg: 0.0,
        };

        assert!(Template::new(&image, &placement).is_none());
    }
}
