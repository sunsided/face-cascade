//! The prepared training data and its on-disk format.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read};
use std::path::Path;

use anyhow::Context;
use serde::{Deserialize, Serialize};

use crate::patch::PATCH_LEN;

/// Index of the frontal patch set in [`Dataset::positives`].
pub const FRONTAL: usize = 0;
/// Index of the half-profile patch set in [`Dataset::positives`].
pub const HALF: usize = 1;
/// Index of the profile patch set in [`Dataset::positives`].
pub const PROFILE: usize = 2;

/// A gray image without usable faces at window scale, used to mine negatives.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scene {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Row-major gray pixels.
    pub pixels: Vec<u8>,
    /// Boxes of all annotated faces as `[x, y, width, height]` in this image's pixels.
    pub faces: Vec<[f32; 4]>,
}

/// A face in a held-out image, for end-to-end evaluation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EvalFace {
    /// The square the detector should report, as `[x, y, side]` in image pixels.
    pub square: [f32; 3],
    /// Approximate yaw in degrees, if the face has landmarks.
    pub yaw_deg: Option<f32>,
    /// Approximate pitch in degrees, positive when looking up, if the face has landmarks.
    pub pitch_deg: Option<f32>,
    /// Whether the face is upright and annotated well enough to count as a miss if not found.
    pub required: bool,
}

/// A held-out image with its faces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalImage {
    /// Image path relative to the WIDER `images` directory.
    pub path: String,
    /// All annotated faces.
    pub faces: Vec<EvalFace>,
}

/// One split (training or validation) of the prepared data.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Dataset {
    /// Face patches per pose, indexed by [`FRONTAL`], [`HALF`] and [`PROFILE`].
    ///
    /// Each set is a flat buffer of [`PATCH_LEN`]-byte patches. Half-profile and
    /// profile faces are mirrored where needed so that all of them face image-right.
    pub positives: [Vec<u8>; 3],
    /// Images to mine negative windows from.
    pub scenes: Vec<Scene>,
    /// Images for end-to-end evaluation; only filled for the validation split.
    pub eval: Vec<EvalImage>,
}

impl Dataset {
    /// Number of patches of the given pose.
    #[must_use]
    pub fn count(&self, pose: usize) -> usize {
        self.positives[pose].len() / PATCH_LEN
    }

    /// Writes the split to `path`.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be created or written.
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
        postcard::to_io(self, BufWriter::new(file))?;

        Ok(())
    }

    /// Reads a split written by [`Dataset::save`].
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be read or decoded.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut bytes = Vec::new();
        BufReader::new(file).read_to_end(&mut bytes)?;

        Ok(postcard::from_bytes(&bytes)?)
    }
}
