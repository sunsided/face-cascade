//! Head pose, landmarks and exact position of a detected face, read off its pixels.
//!
//! The cascade branches only know three coarse yaw classes and nothing about nodding.
//! The [`PoseEstimator`] looks at the face once more: it averages the channels of an
//! [`Integral`] over a grid of cells and feeds them through a very small fully connected
//! network. That costs well under a millisecond per face.
//!
//! Detector boxes sit on the coarse grid of the sliding window and jump between its
//! positions. The estimator also says how far the box is off, and looks again from the
//! corrected box. The result hardly depends on where the detector's box was, which
//! makes it a far steadier anchor for tracking. Where the pupils can be made out in the
//! full image, they replace the coarse eye positions and set the roll.
//!
//! The angles follow the head, not the eyes, so they approximate where somebody looks
//! only as far as the head turns along. They are learned from five facial landmarks,
//! not from measured 3D poses: treat them as consistent rather than exact.

use serde::{Deserialize, Serialize};

use crate::gray::GrayImage;
use crate::integral::{CHANNELS, Integral};
use crate::model::ModelError;
use crate::pupils;

/// Side in pixels of the square patch the estimator looks at.
pub const PATCH: usize = 24;

/// Side of a feature cell in patch pixels.
const CELL: usize = 2;

/// Cells along each side of the patch.
const CELLS: usize = PATCH / CELL;

/// Cells in each direction that count as the surroundings of a cell.
const AROUND: usize = 2;

/// Mean gradient in gray levels that counts as noise and is not amplified.
const NOISE_FLOOR: f32 = 2.0;

/// Number of values [`features`] returns.
pub const FEATURES: usize = CHANNELS * CELLS * CELLS;

/// Number of facial landmarks: both eyes, the nose tip and both mouth corners.
pub const LANDMARKS: usize = 5;

/// Index of the nose tip among the landmarks.
pub const NOSE: usize = 2;

/// Number of network outputs.
///
/// In this order: yaw, pitch and remaining roll in degrees; the shift of the box center
/// (x, y) in box sides and the logarithm of its size change; x and y of every landmark
/// relative to the box center in box sides. Positions are in the upright box frame.
pub const OUTPUTS: usize = 6 + 2 * LANDMARKS;

/// Times the estimator looks at a face, each time from the box corrected by the last look.
const LOOKS: usize = 2;

/// Largest correction per look: box shift in box sides and logarithm of the size change.
const MAX_CORRECTION: f32 = 0.25;

/// Pupils are used for faces turned to the side by at most this many degrees.
const MAX_PUPIL_YAW: f32 = 35.0;

/// Largest believable difference in degrees between the roll of the pupils and of the face.
const MAX_PUPIL_ROLL: f32 = 6.0;

/// Output that takes the place of each landmark in the mirror image.
const MIRRORED: [usize; LANDMARKS] = [1, 0, 2, 4, 3];

/// Samples per patch pixel and axis when cutting a patch; a power of two.
const SUPERSAMPLE: usize = 4;

/// File magic that starts every serialized [`PoseEstimator`].
const MAGIC: &[u8; 4] = b"FCP1";

/// Orientation of a head relative to the camera, in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HeadPose {
    /// Turn to the side, positive when facing the right image border.
    pub yaw_deg: f32,
    /// Nod, positive when looking up.
    pub pitch_deg: f32,
    /// In-plane rotation, positive when tilted clockwise on screen.
    pub roll_deg: f32,
}

/// Everything the estimator knows about a face, in image coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceShape {
    /// Orientation of the head.
    pub pose: HeadPose,
    /// Center of the face box.
    pub center: (f32, f32),
    /// Side of the face box.
    pub size: f32,
    /// Landmarks as `(x, y)`: the eye, then mouth corner nearer the left image border of
    /// the upright face come before their right counterparts, with the nose tip
    /// ([`NOSE`]) in between.
    pub landmarks: [(f32, f32); LANDMARKS],
    /// Whether the eye landmarks and the roll come from located pupils.
    pub pupils: bool,
}

/// A fully connected layer: `output = weights * input + bias`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    /// Weights, one row of input length per output.
    pub weights: Vec<f32>,
    /// One bias per output.
    pub bias: Vec<f32>,
}

impl Layer {
    /// Evaluates the layer.
    #[must_use]
    pub fn apply(&self, input: &[f32]) -> Vec<f32> {
        self.weights
            .chunks_exact(input.len())
            .zip(&self.bias)
            .map(|(row, bias)| bias + row.iter().zip(input).map(|(w, x)| w * x).sum::<f32>())
            .collect()
    }
}

/// Estimates the [`HeadPose`] of faces found by the detector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoseEstimator {
    /// Layers in evaluation order with a rectifier between them.
    ///
    /// The first takes [`FEATURES`] values, the last returns [`OUTPUTS`] values.
    layers: Vec<Layer>,
}

impl PoseEstimator {
    /// Wraps trained layers, or returns `None` if their sizes do not fit together.
    #[must_use]
    pub fn new(layers: Vec<Layer>) -> Option<Self> {
        let outputs = layers.iter().try_fold(FEATURES, |inputs, layer| {
            (layer.weights.len() == inputs * layer.bias.len()).then_some(layer.bias.len())
        });

        (outputs == Some(OUTPUTS)).then_some(Self { layers })
    }

    /// Estimates pose, landmarks and exact position of the face in the square
    /// `(x, y, size)` of `image`.
    ///
    /// `roll_deg` is the roll the face was found at. The estimate corrects it, and
    /// works best when it is off by less than about 20 degrees.
    ///
    /// # Panics
    ///
    /// Never in practice: the number of looks is a positive constant.
    #[must_use]
    pub fn estimate(&self, image: &GrayImage, face: (f32, f32, f32), roll_deg: f32) -> FaceShape {
        let (x, y, size) = face;
        let mut center = (x + size / 2.0, y + size / 2.0);
        let mut size = size;
        let mut roll_deg = roll_deg;
        let mut shape = None;

        for _ in 0..LOOKS {
            let looked = self.look(image, center, size, roll_deg);
            (center, size, roll_deg) = (looked.center, looked.size, looked.pose.roll_deg);
            shape = Some(looked);
        }

        with_pupils(image, shape.expect("there is at least one look"))
    }

    /// Runs the network once on the given box.
    ///
    /// It sees the face and its mirror image and the answers are averaged, so that the
    /// estimate cannot favor one side.
    fn look(&self, image: &GrayImage, center: (f32, f32), size: f32, roll_deg: f32) -> FaceShape {
        let patch = upright_patch(image, center, size, roll_deg);
        let mirrored = unmirror(&self.run(&features(&patch.mirrored())));
        let output: Vec<f32> = self
            .run(&features(&patch))
            .into_iter()
            .zip(mirrored)
            .map(|(seen, reflected)| f32::midpoint(seen, reflected))
            .collect();
        let (sin, cos) = roll_deg.to_radians().sin_cos();
        let to_image = |u: f32, v: f32| {
            (
                center.0 + (u * cos - v * sin) * size,
                center.1 + (u * sin + v * cos) * size,
            )
        };
        let correction = |index: usize| output[index].clamp(-MAX_CORRECTION, MAX_CORRECTION);

        FaceShape {
            pose: HeadPose {
                yaw_deg: output[0].clamp(-90.0, 90.0),
                pitch_deg: output[1].clamp(-90.0, 90.0),
                roll_deg: roll_deg + output[2],
            },
            center: to_image(correction(3), correction(4)),
            size: size * correction(5).exp(),
            landmarks: core::array::from_fn(|i| to_image(output[6 + 2 * i], output[7 + 2 * i])),
            pupils: false,
        }
    }

    /// Network outputs for the [`features`] of a patch, ordered as described at [`OUTPUTS`].
    ///
    /// # Panics
    ///
    /// Never in practice: an estimator without layers cannot be constructed.
    #[must_use]
    pub fn run(&self, features: &[f32]) -> Vec<f32> {
        let (first, rest) = self.layers.split_first().expect("checked on construction");

        rest.iter()
            .fold(first.apply(features), |mut values, layer| {
                for value in &mut values {
                    *value = value.max(0.0);
                }

                layer.apply(&values)
            })
    }

    /// Serializes the estimator.
    ///
    /// # Panics
    ///
    /// Never in practice: plain data always serializes into a growing buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend(postcard::to_allocvec(self).expect("plain data serializes"));

        bytes
    }

    /// Reads an estimator written by [`PoseEstimator::to_bytes`].
    ///
    /// # Errors
    ///
    /// Returns a [`ModelError`] if the bytes are not a valid estimator.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        let payload = bytes.strip_prefix(MAGIC).ok_or(ModelError::BadMagic)?;
        let estimator: Self = postcard::from_bytes(payload).map_err(ModelError::Decode)?;

        Self::new(estimator.layers).ok_or(ModelError::Shape)
    }
}

/// Translates the outputs for a mirrored patch to what they mean for the original one.
fn unmirror(output: &[f32]) -> [f32; OUTPUTS] {
    let mut plain = [0.0; OUTPUTS];
    plain[..6].copy_from_slice(&output[..6]);

    for index in [0, 2, 3] {
        plain[index] = -plain[index];
    }

    for (index, source) in MIRRORED.into_iter().enumerate() {
        plain[6 + 2 * index] = -output[6 + 2 * source];
        plain[7 + 2 * index] = output[7 + 2 * source];
    }

    plain
}

/// Moves the eyes of `shape` to the pupils and takes the roll from them, if both are found.
fn with_pupils(image: &GrayImage, shape: FaceShape) -> FaceShape {
    let roll_deg = shape.pose.roll_deg;
    let pupil = |eye: (f32, f32)| pupils::find(image, eye, shape.size, roll_deg);
    let [left, right, ..] = shape.landmarks;

    if shape.pose.yaw_deg.abs() > MAX_PUPIL_YAW {
        return shape;
    }

    let Some((left, right)) = pupil(left).zip(pupil(right)) else {
        return shape;
    };
    let level = (right.1 - left.1).atan2(right.0 - left.0).to_degrees();

    if (level - roll_deg).abs() > MAX_PUPIL_ROLL {
        return shape;
    }

    let mut refined = shape;
    (refined.landmarks[0], refined.landmarks[1]) = (left, right);
    refined.pose.roll_deg = level;
    refined.pupils = true;

    refined
}

/// Cuts a face out of `image`, turned upright and shrunk to [`PATCH`] pixels.
fn upright_patch(image: &GrayImage, center: (f32, f32), size: f32, roll_deg: f32) -> GrayImage {
    let samples = PATCH * SUPERSAMPLE;
    let spacing = size.max(1.0) / samples as f32;

    image
        .rotated(center, samples, samples, spacing, roll_deg)
        .shrunk(PATCH, PATCH)
}

/// Channel means of a [`PATCH`]-sized image over a grid of cells, with local contrast
/// normalized.
///
/// A shadow across the face changes brightness and contrast slowly from cell to cell.
/// Each gray value is therefore taken relative to its surroundings, and each gradient
/// relative to the gradients around it, which leaves hardly a trace of the shadow.
///
/// # Panics
///
/// Panics if `patch` has a different size.
#[must_use]
pub fn features(patch: &GrayImage) -> Vec<f32> {
    assert_eq!((patch.width(), patch.height()), (PATCH, PATCH));

    let cells = cell_means(patch);
    let (gray, gradients) = cells.split_at(CELLS * CELLS);
    let energy = surroundings(&gradients[..CELLS * CELLS]);
    let level = surroundings(gray);
    let mut values = Vec::with_capacity(FEATURES);

    values.extend(
        gray.iter()
            .zip(&level)
            .zip(&energy)
            .map(|((value, around), scale)| (value - around) / (scale + NOISE_FLOOR)),
    );

    for channel in gradients.as_chunks::<{ CELLS * CELLS }>().0 {
        let scaled = channel.iter().zip(&energy);
        values.extend(scaled.map(|(value, scale)| value / (scale + NOISE_FLOOR)));
    }

    values
}

/// Mean of every channel over every cell, channel by channel in gray levels.
fn cell_means(patch: &GrayImage) -> Vec<f32> {
    let integral = Integral::new(patch);
    let layout = integral.layout();
    let sums = integral.sums();
    let mut means = Vec::with_capacity(FEATURES);

    for channel in 0..CHANNELS {
        for row in 0..CELLS {
            for column in 0..CELLS {
                let top = channel * layout.plane + row * CELL * layout.stride + column * CELL;
                let bottom = top + CELL * layout.stride;
                let sum = sums[bottom + CELL] + sums[top] - sums[bottom] - sums[top + CELL];
                means.push(sum as f32 / (CELL * CELL) as f32);
            }
        }
    }

    means
}

/// Mean of each cell and the cells up to [`AROUND`] away from it.
fn surroundings(cells: &[f32]) -> Vec<f32> {
    let near = |at: usize| at.saturating_sub(AROUND)..(at + AROUND + 1).min(CELLS);

    (0..CELLS * CELLS)
        .map(|index| {
            let (rows, columns) = (near(index / CELLS), near(index % CELLS));
            let count = rows.len() * columns.len();
            let sum: f32 = rows
                .flat_map(|row| &cells[row * CELLS + columns.start..row * CELLS + columns.end])
                .sum();

            sum / count as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An estimator that ignores its input: looking down, 0.1 box sides further down.
    ///
    /// Its claims of yaw and roll to one side must cancel against the mirror image.
    fn constant() -> PoseEstimator {
        let mut bias = vec![0.0; OUTPUTS];
        (bias[0], bias[1], bias[2], bias[4]) = (20.0, -5.0, 3.0, 0.1);

        PoseEstimator::new(vec![Layer {
            weights: vec![0.0; FEATURES * OUTPUTS],
            bias,
        }])
        .unwrap()
    }

    /// Every look adds its corrections along the upright box axes; bytes round-trip.
    #[test]
    fn corrects_box_and_round_trips() {
        let image = GrayImage::new(60, 60, vec![80; 3600]).unwrap();
        let estimator = PoseEstimator::from_bytes(&constant().to_bytes()).unwrap();
        let shape = estimator.estimate(&image, (5.0, 5.0, 50.0), 90.0);

        assert_eq!(estimator, constant());
        assert!((shape.pose.roll_deg - 90.0).abs() < 1e-3);
        assert!(shape.pose.yaw_deg.abs() < 1e-4);
        assert!((shape.pose.pitch_deg + 5.0).abs() < 1e-4);
        // At 90 degrees of roll the box's down is the image's left.
        assert!((shape.center.0 - 20.0).abs() < 0.1, "{:?}", shape.center);
    }

    /// Features do not change with brightness and contrast, up to integer rounding of gradients.
    #[test]
    fn features_ignore_exposure() {
        let patch = |gain: usize, offset: usize| {
            let data = (0..PATCH * PATCH).map(|i| (i * 7 % 50 * gain + offset) as u8);
            GrayImage::new(PATCH, PATCH, data.collect()).unwrap()
        };

        for (a, b) in features(&patch(1, 10)).iter().zip(features(&patch(3, 60))) {
            assert!((a - b).abs() < 0.05, "{a} vs {b}");
        }
    }

    /// Layers whose sizes do not chain are refused.
    #[test]
    fn rejects_mismatched_layers() {
        let layer = Layer {
            weights: vec![0.0; 4],
            bias: vec![0.0; 3],
        };

        assert!(PoseEstimator::new(vec![layer]).is_none());
        assert!(PoseEstimator::new(Vec::new()).is_none());
    }
}
