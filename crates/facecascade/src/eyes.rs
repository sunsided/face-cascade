//! Locating the eyes inside a detected face, as independent evidence for it.
//!
//! A face box from the cascade says "this window looks like a face as a whole".
//! Finding an eye where the box implies one is a second, largely independent
//! observation. It can be used to weigh the detection's confidence, and the two
//! eye positions give the in-plane rotation of the head.
//!
//! The eye locator is an ordinary [`Model`] with a single mirrored branch that
//! was trained on eye patches as wide as the eye-to-mouth distance. The branch
//! as trained finds the eye on the left of the image, its mirror image the one on
//! the right.

use crate::detect::{Candidate, Detector, Params};
use crate::gray::GrayImage;
use crate::model::Model;
use crate::nms::merge_candidates;

/// Side of a face box in eye-to-mouth distances, as the face cascades are trained.
const FACE_PER_REACH: f32 = 2.89;

/// The search region is the face box grown by this fraction of its side on every edge.
const MARGIN: f32 = 0.1;

/// Eyes are only accepted in the upper part of the face box, down to this fraction of its side.
const LOWEST_EYE: f32 = 0.62;

/// Largest eye patch searched for, as a multiple of the expected one.
const LARGEST_PATCH: f32 = 1.3;

/// An eye on the left of the image must lie left of this fraction of the face box; mirrored for the right.
const FARTHEST_ACROSS: f32 = 0.66;

/// A located eye.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eye {
    /// Horizontal position of the eye center in image pixels.
    pub x: f32,
    /// Vertical position of the eye center in image pixels.
    pub y: f32,
    /// Calibrated confidence in `0..=1`.
    pub confidence: f32,
}

/// The eyes found inside one face box, named by their side of the image.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Eyes {
    /// The eye nearer the left image border, which is the person's right eye in an unmirrored image.
    pub left: Option<Eye>,
    /// The eye nearer the right image border.
    pub right: Option<Eye>,
}

impl Eyes {
    /// How strongly the eyes support the face, in `0..=1`.
    ///
    /// A face looking at the camera should show both eyes, so the support is the
    /// mean of both confidences with a missing eye counting as zero. From a yaw of
    /// 25 degrees on, the far eye is often hidden and the better eye alone counts.
    #[must_use]
    pub fn support(&self, yaw_deg: f32) -> f32 {
        let left = self.left.map_or(0.0, |eye| eye.confidence);
        let right = self.right.map_or(0.0, |eye| eye.confidence);

        if yaw_deg.abs() < 25.0 {
            f32::midpoint(left, right)
        } else {
            left.max(right)
        }
    }

    /// In-plane rotation of the head in degrees from the line through both eyes.
    ///
    /// Positive when the eye on the right of the image is lower. `None` unless both eyes were found.
    #[must_use]
    pub fn roll_deg(&self) -> Option<f32> {
        let (left, right) = self.left.zip(self.right)?;

        Some((right.y - left.y).atan2(right.x - left.x).to_degrees())
    }

    /// Scales a face confidence by the eye support: unsupported faces keep half of it.
    #[must_use]
    pub fn weigh(&self, confidence: f32, yaw_deg: f32) -> f32 {
        confidence * (0.5 + 0.5 * self.support(yaw_deg))
    }
}

/// Finds eyes inside face boxes.
#[derive(Debug)]
pub struct EyeFinder {
    /// Detector running the eye model.
    detector: Detector,
}

impl EyeFinder {
    /// Creates a finder for an eye model, as trained by `fc-train train --single`.
    #[must_use]
    pub fn new(model: Model) -> Self {
        Self {
            detector: Detector::new(model),
        }
    }

    /// Searches the face box `(x, y, size)` of `image` for its eyes.
    ///
    /// The box is the one around the upright head; `roll_deg` is how far the head is
    /// tilted clockwise on screen. "Left" and "right" refer to the upright head.
    ///
    /// The upper part of the box is turned upright and resampled so that an eye patch is exactly
    /// one detection window, which makes the search a few thousand windows at most
    /// regardless of the face size.
    pub fn find(&mut self, image: &GrayImage, face: (f32, f32, f32), roll_deg: f32) -> Eyes {
        let (x, y, size) = face;
        let window = f32::from(self.detector.model().window);
        // The region in face sizes relative to the box; patches reach half their side below an eye.
        let across = 1.0 + 2.0 * MARGIN;
        let down = MARGIN + LOWEST_EYE + LARGEST_PATCH / FACE_PER_REACH / 2.0;
        let center = (x + size / 2.0, y + size / 2.0);
        let (sin, cos) = roll_deg.to_radians().sin_cos();
        let shift = (down / 2.0 - MARGIN - 0.5) * size;
        let crop = image.rotated(
            (center.0 - shift * sin, center.1 + shift * cos),
            (across * size) as usize,
            (down * size) as usize,
            1.0,
            roll_deg,
        );
        let (left, top) = (x - MARGIN * size, y - MARGIN * size);
        let factor = window * FACE_PER_REACH / size;
        let width = (crop.width() as f32 * factor) as usize;
        let height = (crop.height() as f32 * factor) as usize;

        if width.min(height) < usize::from(self.detector.model().window) {
            return Eyes::default();
        }

        let region = crop.shrunk(width, height);
        let params = Params {
            min_size: window,
            max_size: window * LARGEST_PATCH,
            scale_factor: 1.12,
            step: 2,
            min_confidence: 0.0,
            ..Params::default()
        };
        let to_upright = |candidate: &Candidate| {
            let half = candidate.size / 2.0;

            Candidate {
                x: left + (candidate.x + half) / factor,
                y: top + (candidate.y + half) / factor,
                ..*candidate
            }
        };
        let to_image = |eye: Eye| {
            let (u, v) = (eye.x - center.0, eye.y - center.1);

            Eye {
                x: center.0 + u * cos - v * sin,
                y: center.1 + u * sin + v * cos,
                ..eye
            }
        };
        let hits: Vec<Candidate> = self
            .detector
            .candidates(&region, &params)
            .iter()
            .map(to_upright)
            .collect();

        Eyes {
            left: best_eye(&hits, face, true).map(to_image),
            right: best_eye(&hits, face, false).map(to_image),
        }
    }
}

/// The strongest eye on one side of the image among hits whose `x`/`y` are already eye centers.
///
/// Hits of the cascade as trained (positive yaw marker) are eyes on the left of
/// the image, hits of its mirror image eyes on the right. Hits outside the part
/// of the face box where that eye can be are ignored.
fn best_eye(hits: &[Candidate], face: (f32, f32, f32), on_left: bool) -> Option<Eye> {
    let (x, y, size) = face;
    let plausible = |hit: &&Candidate| {
        let across = (hit.x - x) / size;
        let down = (hit.y - y) / size;
        let side_ok = if on_left {
            across < FARTHEST_ACROSS
        } else {
            across > 1.0 - FARTHEST_ACROSS
        };

        (hit.yaw_deg > 0.0) == on_left && side_ok && (0.0..LOWEST_EYE).contains(&down)
    };
    // Merging works on top-left corners; shift the centers there and back.
    let corners = hits.iter().filter(plausible).map(|hit| Candidate {
        x: hit.x - hit.size / 2.0,
        y: hit.y - hit.size / 2.0,
        ..*hit
    });
    let merged = merge_candidates(corners.collect(), 0.3, 2);
    let best = merged.first()?;

    Some(Eye {
        x: best.x + best.size / 2.0,
        y: best.y + best.size / 2.0,
        confidence: best.confidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An eye with the given position and confidence.
    fn eye(x: f32, y: f32, confidence: f32) -> Eye {
        Eye { x, y, confidence }
    }

    /// Frontal faces need both eyes for full support, turned faces only one.
    #[test]
    fn support_depends_on_yaw() {
        let one = Eyes {
            left: Some(eye(10.0, 10.0, 0.8)),
            right: None,
        };

        assert!((one.support(0.0) - 0.4).abs() < 1e-6);
        assert!((one.support(60.0) - 0.8).abs() < 1e-6);
        assert!((one.weigh(1.0, 60.0) - 0.9).abs() < 1e-6);
        assert!(Eyes::default().weigh(1.0, 0.0) < 0.51);
    }

    /// Level eyes mean no roll; a lower eye on the right means positive roll.
    #[test]
    fn roll_from_eye_line() {
        let level = Eyes {
            left: Some(eye(10.0, 10.0, 1.0)),
            right: Some(eye(30.0, 10.0, 1.0)),
        };
        let tilted = Eyes {
            right: Some(eye(30.0, 30.0, 1.0)),
            ..level
        };

        assert!(level.roll_deg().unwrap().abs() < 1e-4);
        assert!((tilted.roll_deg().unwrap() - 45.0).abs() < 1e-3);
        assert!(Eyes::default().roll_deg().is_none());
    }
}
