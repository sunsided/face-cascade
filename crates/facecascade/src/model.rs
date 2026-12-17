//! The trained model: weak learners, cascades, pose branches and their binary format.

use core::fmt;

use serde::{Deserialize, Serialize};

use crate::feature::Feature;
use crate::fixed::MAX_WINDOW;

/// Number of bins in the look-up table of a weak learner.
pub const BINS: usize = 16;

/// File magic that starts every serialized [`Model`].
const MAGIC: &[u8; 4] = b"FCM1";

/// A weak learner: a Haar feature whose normalized value indexes a table of votes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Weak {
    /// The feature to evaluate.
    pub feature: Feature,
    /// Normalized feature value at the lower edge of bin zero.
    pub lo: f32,
    /// Bins per unit of normalized feature value.
    pub inv_step: f32,
    /// Vote added to the running score for each bin. Positive means "face".
    pub lut: [f32; BINS],
    /// The window is rejected when the running score falls below this value after the vote.
    ///
    /// `f32::NEG_INFINITY` means the learner never rejects.
    pub reject: f32,
}

impl Weak {
    /// Maps a normalized feature value to its table bin, clamping at both ends.
    #[must_use]
    pub fn bin(&self, value: f32) -> usize {
        // A float-to-int cast saturates and maps NaN to zero, so this cannot go out of range.
        (((value - self.lo) * self.inv_step) as i32).clamp(0, BINS as i32 - 1) as usize
    }
}

/// Maps a cascade score to a probability-like confidence: `1 / (1 + exp(-(a * s + b)))`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    /// Slope applied to the score.
    pub a: f32,
    /// Offset added after scaling.
    pub b: f32,
}

impl Calibration {
    /// Confidence in `0..=1` for a cascade score.
    #[must_use]
    pub fn confidence(&self, score: f32) -> f32 {
        1.0 / (1.0 + (-(self.a * score + self.b)).exp())
    }
}

impl Default for Calibration {
    fn default() -> Self {
        Self { a: 1.0, b: 0.0 }
    }
}

/// A soft cascade: weak learners evaluated in order with early rejection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Cascade {
    /// The weak learners in evaluation order.
    pub weaks: Vec<Weak>,
    /// Score-to-confidence mapping fitted on held-out data.
    pub calibration: Calibration,
}

/// Head pose a branch was trained for, without the left/right distinction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pose {
    /// Looking at the camera.
    Frontal,
    /// Turned roughly 20 to 55 degrees.
    Half,
    /// Turned more than roughly 55 degrees.
    Profile,
}

/// One pose-specific cascade behind the shared root.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Branch {
    /// The pose this branch detects.
    pub pose: Pose,
    /// Nominal yaw of the training faces in degrees, positive when facing image-right.
    pub yaw_deg: f32,
    /// Whether to also run the branch with mirrored features to catch left-facing heads.
    pub mirror: bool,
    /// The cascade trained on right-facing (or frontal) faces.
    pub cascade: Cascade,
}

/// A complete multi-view face detector model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Model {
    /// Side of the square detection window in pixels.
    pub window: u8,
    /// Cascade every window must pass first; trained on faces of all poses.
    ///
    /// Its final score is the starting score of every branch.
    pub root: Cascade,
    /// Pose branches evaluated on windows that pass the root.
    pub branches: Vec<Branch>,
}

/// Error from decoding a serialized [`Model`].
#[derive(Debug)]
pub enum ModelError {
    /// The data does not start with the expected file magic.
    BadMagic,
    /// The payload after the magic could not be decoded.
    Decode(postcard::Error),
    /// The decoded layers do not fit together.
    Shape,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "not a face cascade model (bad magic)"),
            Self::Decode(error) => write!(f, "corrupt face cascade model: {error}"),
            Self::Shape => write!(f, "the model's layers or features do not fit together"),
        }
    }
}

impl core::error::Error for ModelError {}

impl Model {
    /// Decodes a model written by [`Model::to_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::BadMagic`] if the data is not a model file and
    /// [`ModelError::Decode`] if it is truncated or corrupt. Returns
    /// [`ModelError::Shape`] if the window is larger than
    /// [`MAX_WINDOW`], a rectangle leaves the window, or a
    /// feature's weights have no integer form (see [`Feature::integer_weights`]).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        let payload = bytes.strip_prefix(MAGIC).ok_or(ModelError::BadMagic)?;
        let model: Self = postcard::from_bytes(payload).map_err(ModelError::Decode)?;

        if model.fits_integer_path() {
            Ok(model)
        } else {
            Err(ModelError::Shape)
        }
    }

    /// Whether the integer-only detector can evaluate every weak learner of the model.
    fn fits_integer_path(&self) -> bool {
        let cascades = core::iter::once(&self.root).chain(self.branches.iter().map(|b| &b.cascade));
        let inside = |weak: &Weak| {
            weak.feature.rects.iter().all(|r| {
                u16::from(r.x) + u16::from(r.w) <= u16::from(self.window)
                    && u16::from(r.y) + u16::from(r.h) <= u16::from(self.window)
            })
        };

        self.window <= MAX_WINDOW
            && cascades
                .flat_map(|cascade| &cascade.weaks)
                .all(|weak| inside(weak) && weak.feature.integer_weights().is_some())
    }

    /// Encodes the model in its compact binary format.
    ///
    /// # Panics
    ///
    /// Panics only if the allocator fails; the model contains nothing unserializable.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        let payload = postcard::to_allocvec(self).expect("model types are serializable");
        bytes.extend_from_slice(&payload);

        bytes
    }

    /// Total number of weak learners across the root and all branches.
    #[must_use]
    pub fn weak_count(&self) -> usize {
        let branches: usize = self.branches.iter().map(|b| b.cascade.weaks.len()).sum();

        self.root.weaks.len() + branches
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model survives a round trip through its binary format.
    #[test]
    fn round_trip() {
        let weak = Weak {
            feature: Feature::contrast((0, 0, 4, 4), &[(0, 0, 2, 4)]),
            lo: -1.0,
            inv_step: 8.0,
            lut: [0.25; BINS],
            reject: f32::NEG_INFINITY,
        };
        let cascade = Cascade {
            weaks: vec![weak],
            calibration: Calibration::default(),
        };
        let model = Model {
            window: 24,
            root: cascade.clone(),
            branches: vec![Branch {
                pose: Pose::Half,
                yaw_deg: 40.0,
                mirror: true,
                cascade,
            }],
        };

        assert_eq!(Model::from_bytes(&model.to_bytes()).unwrap(), model);
        assert!(matches!(
            Model::from_bytes(b"nope"),
            Err(ModelError::BadMagic)
        ));
    }

    /// Bin lookup clamps values outside the table range.
    #[test]
    fn bin_clamps() {
        let weak = Weak {
            feature: Feature::contrast((0, 0, 4, 4), &[(0, 0, 2, 4)]),
            lo: -1.0,
            inv_step: 8.0,
            lut: [0.0; BINS],
            reject: 0.0,
        };

        assert_eq!(weak.bin(-5.0), 0);
        assert_eq!(weak.bin(5.0), BINS - 1);
        assert_eq!(weak.bin(0.0), 8);
        assert_eq!(weak.bin(f32::NAN), 0);
    }
}
