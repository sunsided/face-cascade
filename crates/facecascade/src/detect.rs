//! The sliding-window detector: pyramid, scan, pose branches and merging.

use crate::fixed::{FixedCascade, FixedWeak, quantize, score_to_f32};
use crate::gray::GrayImage;
use crate::integral::Integral;
use crate::model::Model;
use crate::nms::merge_candidates;

/// Coarse viewing direction of a detected face.
///
/// Left and right refer to the image: a face looking toward the right image border
/// is "right", whether or not the image is a mirrored camera preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum View {
    /// Side view, nose toward the left image border.
    ProfileLeft,
    /// Turned toward the left image border.
    HalfLeft,
    /// Looking at the camera.
    Frontal,
    /// Turned toward the right image border.
    HalfRight,
    /// Side view, nose toward the right image border.
    ProfileRight,
}

impl View {
    /// Classifies a yaw angle in degrees, positive toward the right image border.
    #[must_use]
    pub fn from_yaw(yaw_deg: f32) -> Self {
        match yaw_deg {
            y if y < -55.0 => Self::ProfileLeft,
            y if y < -20.0 => Self::HalfLeft,
            y if y <= 20.0 => Self::Frontal,
            y if y <= 55.0 => Self::HalfRight,
            _ => Self::ProfileRight,
        }
    }
}

/// A single window that passed the root and one pose branch, before merging.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Left edge in source image pixels.
    pub x: f32,
    /// Top edge in source image pixels.
    pub y: f32,
    /// Side of the square window in source image pixels.
    pub size: f32,
    /// Raw score of the pose branch.
    pub score: f32,
    /// Calibrated confidence in `0..=1`.
    pub confidence: f32,
    /// Nominal yaw of the branch that fired, in degrees.
    pub yaw_deg: f32,
}

/// A detected face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    /// Left edge of the square face box in source image pixels.
    pub x: f32,
    /// Top edge of the square face box in source image pixels.
    pub y: f32,
    /// Side of the square face box in source image pixels.
    pub size: f32,
    /// Calibrated confidence in `0..=1` of the strongest window in the cluster.
    pub confidence: f32,
    /// Raw cascade score of the strongest window in the cluster.
    pub score: f32,
    /// Coarse viewing direction derived from [`Detection::yaw_deg`].
    pub view: View,
    /// Estimated yaw in degrees, positive when facing the right image border.
    ///
    /// A confidence-weighted blend of the nominal angles of all pose branches that
    /// fired on this face, so treat it as accurate to about 15 to 20 degrees.
    pub yaw_deg: f32,
    /// In-plane rotation the face was searched at, in degrees, clockwise on screen.
    ///
    /// Zero unless it comes from [`Detector::detect_rolled`]. The box is the square
    /// around the same center, not the rotated one.
    pub roll_deg: f32,
    /// Number of raw windows merged into this detection.
    pub neighbors: u32,
}

/// Tuning knobs of a detection pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// Smallest face side to look for, in source pixels. Larger is much faster.
    pub min_size: f32,
    /// Largest face side to look for, in source pixels.
    pub max_size: f32,
    /// Ratio between consecutive pyramid levels; must be greater than one.
    pub scale_factor: f32,
    /// Window step in pyramid-level pixels. Two is a good speed/recall trade-off.
    pub step: usize,
    /// Raw windows below this confidence are discarded before merging.
    pub min_confidence: f32,
    /// Overlap at which two raw windows count as the same face.
    pub merge_iou: f32,
    /// Minimum number of raw windows a face needs to be reported.
    pub min_neighbors: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            min_size: 48.0,
            max_size: f32::INFINITY,
            scale_factor: 1.2,
            step: 2,
            min_confidence: 0.5,
            merge_iou: 0.3,
            min_neighbors: 2,
        }
    }
}

/// A pose branch compiled for one pyramid level.
#[derive(Debug, Default)]
struct LevelBranch {
    /// The quantized cascade resolved for the level, possibly mirrored.
    cascade: FixedCascade,
    /// Index of the model branch it came from.
    branch: usize,
    /// Yaw in degrees reported for hits of this cascade.
    yaw_deg: f32,
}

/// A multi-view face detector with reusable scratch buffers.
///
/// Keep one instance alive across frames; the pyramid and integral buffers are
/// reused, so a detection pass does not allocate once it has warmed up.
#[derive(Debug)]
pub struct Detector {
    /// The model being evaluated.
    model: Model,
    /// The root cascade quantized for integer evaluation.
    root: Vec<FixedWeak>,
    /// Each branch's cascade quantized for integer evaluation, in model order.
    branches: Vec<Vec<FixedWeak>>,
    /// The source image shrunk by powers of two; index `i` is `1 / 2^i` scale.
    mips: Vec<GrayImage>,
    /// Scratch image for the current pyramid level.
    level: GrayImage,
    /// Scratch integral tables for the current pyramid level.
    integral: Integral,
}

impl Detector {
    /// Creates a detector for `model`.
    ///
    /// # Panics
    ///
    /// Panics if a feature's weights have no integer form, which
    /// [`Model::from_bytes`] rules out for loaded models.
    #[must_use]
    pub fn new(model: Model) -> Self {
        Self {
            root: quantize(&model.root),
            branches: model
                .branches
                .iter()
                .map(|b| quantize(&b.cascade))
                .collect(),
            model,
            mips: Vec::new(),
            level: GrayImage::default(),
            integral: Integral::default(),
        }
    }

    /// The model this detector evaluates.
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Detects faces in `image`, strongest first.
    pub fn detect(&mut self, image: &GrayImage, params: &Params) -> Vec<Detection> {
        let candidates = self.candidates(image, params);

        merge_candidates(candidates, params.merge_iou, params.min_neighbors)
    }

    /// Detects faces inside the rectangle `(x, y, width, height)` of `image` only.
    ///
    /// Coordinates of the result are in the frame of the full image. This is the
    /// fast path for tracking: search a small region around the predicted position
    /// at the predicted size instead of the whole frame.
    pub fn detect_in(
        &mut self,
        image: &GrayImage,
        region: (usize, usize, usize, usize),
        params: &Params,
    ) -> Vec<Detection> {
        let crop = image.crop(region.0, region.1, region.2, region.3);
        let mut detections = self.detect(&crop, params);

        for detection in &mut detections {
            detection.x += region.0 as f32;
            detection.y += region.1 as f32;
        }

        detections
    }

    /// Detects faces tilted clockwise by about `roll_deg` around `center`.
    ///
    /// The cascades only know upright faces, so a `size` (width, height) cut around
    /// `center` is turned upright first. Detections are reported in the coordinates of
    /// `image`. Faces within about 15 degrees of `roll_deg` are found.
    pub fn detect_rolled(
        &mut self,
        image: &GrayImage,
        center: (f32, f32),
        size: (f32, f32),
        roll_deg: f32,
        params: &Params,
    ) -> Vec<Detection> {
        let window = f32::from(self.model.window);
        let mut shrink = 1.0;
        let mut half: Option<GrayImage> = None;

        // Turning pixels the pyramid would average away anyway is wasted work.
        while params.min_size / (window * shrink) >= 2.0 {
            half = Some(half.as_ref().unwrap_or(image).halved());
            shrink *= 2.0;
        }

        let (width, height) = (size.0 / shrink, size.1 / shrink);
        let upright = half.as_ref().unwrap_or(image).rotated(
            (center.0 / shrink, center.1 / shrink),
            width as usize,
            height as usize,
            1.0,
            roll_deg,
        );
        let params = Params {
            min_size: params.min_size / shrink,
            max_size: params.max_size / shrink,
            ..*params
        };
        let (sin, cos) = roll_deg.to_radians().sin_cos();
        let mut detections = self.detect(&upright, &params);

        for detection in &mut detections {
            let half = detection.size / 2.0;
            let u = (detection.x + half - upright.width() as f32 / 2.0) * shrink;
            let v = (detection.y + half - upright.height() as f32 / 2.0) * shrink;
            detection.size *= shrink;
            detection.x = center.0 + u * cos - v * sin - detection.size / 2.0;
            detection.y = center.1 + u * sin + v * cos - detection.size / 2.0;
            detection.roll_deg = roll_deg;
        }

        detections
    }

    /// Returns every raw window that passes the model, without merging.
    pub fn candidates(&mut self, image: &GrayImage, params: &Params) -> Vec<Candidate> {
        let window = f32::from(self.model.window);
        let mut scale = (params.min_size / window).max(1.0);
        let mut candidates = Vec::new();

        self.build_mips(image, scale);

        while window * scale <= params.max_size {
            let width = (image.width() as f32 / scale) as usize;
            let height = (image.height() as f32 / scale) as usize;

            if width.min(height) < usize::from(self.model.window) {
                break;
            }

            self.prepare_level(scale, width, height);
            self.scan_level(scale, params, &mut candidates);
            scale *= params.scale_factor.max(1.01);
        }

        candidates
    }

    /// Fills the chain of half-size copies needed for all scales from `min_scale` up.
    fn build_mips(&mut self, image: &GrayImage, min_scale: f32) {
        let window = usize::from(self.model.window);
        self.mips.clear();

        if min_scale < 2.0 {
            self.mips.push(image.clone());
        } else {
            // The full-resolution copy is never sampled; keep the slot but skip the copy.
            self.mips.push(GrayImage::default());
            self.mips.push(image.halved());
        }

        loop {
            let last = self.mips.last().expect("at least one level was pushed");

            if last.width().min(last.height()) < 2 * window {
                break;
            }

            let next = if self.mips.len() == 1 {
                image.halved()
            } else {
                last.halved()
            };
            self.mips.push(next);
        }
    }

    /// Renders the pyramid level for `scale` and rebuilds the integral tables.
    fn prepare_level(&mut self, scale: f32, width: usize, height: usize) {
        let wanted = (scale.log2().floor().max(0.0)) as usize;
        let mip = wanted.min(self.mips.len() - 1);

        self.mips[mip].resize_into(width, height, &mut self.level);
        self.integral.rebuild(&self.level);
    }

    /// Compiles the root and all branches (and their mirrors) for the current level.
    fn compile_level(&self) -> (FixedCascade, Vec<LevelBranch>) {
        let layout = self.integral.layout();
        let window = self.model.window;
        let root = FixedCascade::new(&self.root, layout, window, false);
        let mut branches = Vec::new();

        for (index, (branch, weaks)) in self.model.branches.iter().zip(&self.branches).enumerate() {
            branches.push(LevelBranch {
                cascade: FixedCascade::new(weaks, layout, window, false),
                branch: index,
                yaw_deg: branch.yaw_deg,
            });

            if branch.mirror {
                branches.push(LevelBranch {
                    cascade: FixedCascade::new(weaks, layout, window, true),
                    branch: index,
                    yaw_deg: -branch.yaw_deg,
                });
            }
        }

        (root, branches)
    }

    /// Slides the window over the current level and appends every hit to `out`.
    fn scan_level(&self, scale: f32, params: &Params, out: &mut Vec<Candidate>) {
        let window = usize::from(self.model.window);
        let (root, branches) = self.compile_level();
        let sums = self.integral.sums();
        let step = params.step.max(1);

        for y in (0..=self.integral.height() - window).step_by(step) {
            for x in (0..=self.integral.width() - window).step_by(step) {
                let origin = self.integral.origin(x, y);
                let norm = self.integral.norm(origin, window);

                let Some(root_score) = root.score(sums, origin, norm, 0) else {
                    continue;
                };

                for level_branch in &branches {
                    let Some(score) = level_branch.cascade.score(sums, origin, norm, root_score)
                    else {
                        continue;
                    };
                    let score = score_to_f32(score);
                    let calibration = self.model.branches[level_branch.branch].cascade.calibration;
                    let confidence = calibration.confidence(score);

                    if confidence >= params.min_confidence {
                        out.push(Candidate {
                            x: x as f32 * scale,
                            y: y as f32 * scale,
                            size: window as f32 * scale,
                            score,
                            confidence,
                            yaw_deg: level_branch.yaw_deg,
                        });
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature::Feature;
    use crate::model::{BINS, Branch, Calibration, Cascade, Pose, Weak};

    /// A model whose only feature fires on windows that are bright on the left half.
    fn left_bright_model() -> Model {
        let mut lut = [-1.0; BINS];
        lut[BINS - 4..].fill(1.0);
        let weak = Weak {
            feature: Feature::contrast((0, 0, 24, 24), &[(0, 0, 12, 24)]),
            lo: -2.0,
            inv_step: BINS as f32 / 4.0,
            lut,
            reject: 0.0,
        };
        let cascade = Cascade {
            weaks: vec![weak],
            calibration: Calibration::default(),
        };

        Model {
            window: 24,
            root: Cascade::default(),
            branches: vec![Branch {
                pose: Pose::Half,
                yaw_deg: 40.0,
                mirror: true,
                cascade,
            }],
        }
    }

    /// A 96x96 image split down the middle into a bright and a dark half.
    fn split_image(bright_left: bool) -> GrayImage {
        let data = (0..96 * 96)
            .map(|i| {
                if (i % 96 < 48) == bright_left {
                    250
                } else {
                    10
                }
            })
            .collect();

        GrayImage::new(96, 96, data).unwrap()
    }

    /// Windows centered on the edge fire, and the mirrored branch reports the mirrored yaw.
    #[test]
    fn finds_edge_and_mirror() {
        let mut detector = Detector::new(left_bright_model());
        let params = Params {
            min_size: 40.0,
            ..Params::default()
        };

        let right = detector.detect(&split_image(true), &params);
        let left = detector.detect(&split_image(false), &params);

        assert!(!right.is_empty() && !left.is_empty());
        assert!(right[0].yaw_deg > 0.0 && left[0].yaw_deg < 0.0);
        assert!((right[0].x + right[0].size / 2.0 - 48.0).abs() < 6.0);
    }

    /// Yaw angles map to the five coarse views.
    #[test]
    fn view_from_yaw() {
        assert_eq!(View::from_yaw(-80.0), View::ProfileLeft);
        assert_eq!(View::from_yaw(-30.0), View::HalfLeft);
        assert_eq!(View::from_yaw(0.0), View::Frontal);
        assert_eq!(View::from_yaw(30.0), View::HalfRight);
        assert_eq!(View::from_yaw(80.0), View::ProfileRight);
    }
}
