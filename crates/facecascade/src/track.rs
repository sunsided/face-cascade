//! Frame-to-frame face tracking with one Kalman filter per face.
//!
//! Scanning the whole frame at every scale is wasted work once a face has been
//! found: it will be close to where it was. The [`Tracker`] predicts each face
//! with a constant-velocity model and only searches a small region around the
//! prediction at about the predicted size. A full scan runs every few frames to
//! pick up new faces, and whenever nothing is being tracked.
//!
//! The cascades only know upright faces. Each track therefore carries the head's
//! roll and the local search turns its region upright by it. Full scans take turns through a fixed set
//! of rolls, one per scan, so that tilted heads are picked up without making any
//! single frame more expensive.
//!
//! With a [`PoseEstimator`] (see [`Tracker::with_estimator`]) every match is measured
//! again: the estimator returns a finer box than the sliding window can, together with
//! head pose and landmarks. From frame to frame the face is then followed by aligning
//! it with its previous image, which is exact but drifts; the estimator's box only
//! pulls slowly against that drift.
//!
//! ```mermaid
//! flowchart LR
//!   predict[predict every track] --> local[search around each prediction]
//!   local --> correct[correct with the match, or count a miss]
//!   correct --> due{full scan due?}
//!   due -- yes --> full[scan the frame, start tracks for new faces]
//!   due -- no --> retire
//!   full --> retire[retire tracks that were lost]
//! ```

use minikalman::prelude::*;
use minikalman::regular::builder::{
    KalmanFilterBuilder, KalmanFilterObservationType, KalmanFilterType,
};

use crate::align::{Placement, Template};
use crate::detect::{Detection, Detector, Params, View};
use crate::gray::GrayImage;
use crate::nms::iou;
use crate::pose::{FaceShape, LANDMARKS, PoseEstimator};
use crate::steady::SteadyShape;

/// Filter states: center x, center y, size and their rates of change per second.
const STATES: usize = 6;

/// Observed quantities: center x, center y and size.
const OBSERVATIONS: usize = 3;

/// Rolls in degrees that consecutive full scans go through.
///
/// Every other scan is upright: most heads are, and faces the detector finds only now and
/// then, such as profiles in dim light, need many tries.
const SCAN_ROLLS: [f32; 8] = [0.0, 30.0, 0.0, -30.0, 0.0, 60.0, 0.0, -60.0];

/// Roll offsets in degrees tried around a track's roll, indexed by its consecutive misses.
const RETRY_ROLLS: [f32; 3] = [0.0, 20.0, -20.0];

/// Rolls smaller than this, in degrees, are searched without turning the image.
const LEVEL_ROLL: f32 = 6.0;

/// Overlap with the detection from which the predicted box is good enough to measure from.
const TRUSTED_IOU: f32 = 0.5;

/// Share of the difference between estimated and aligned box that is corrected per second.
const DRIFT_PULL: f32 = 2.0;

/// The same for the roll, whose estimates are noisier compared to how exact the alignment is.
const ROLL_PULL: f32 = 0.7;

/// Difference in face sizes beyond which the alignment has lost the face.
const MAX_DRIFT: f32 = 0.2;

/// Share of a box that must lie within a larger one to count as a part of that face.
const NESTED_SHARE: f32 = 0.6;

/// Largest size of such a part relative to the face.
const NESTED_SIZE: f32 = 0.75;

/// How much slower a face's size changes than its position, for the process noise.
const SIZE_CALM: f32 = 0.3;

/// Settings of a [`Tracker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// A full-frame scan runs every this many frames while faces are tracked.
    pub full_scan_every: u32,
    /// Side of the local search region in predicted face sizes.
    pub search_scale: f32,
    /// Local search covers face sizes within this factor of the prediction.
    pub size_tolerance: f32,
    /// A track is dropped after this many consecutive frames without a match.
    pub max_misses: u32,
    /// A track is reported once it was matched this many times.
    pub min_hits: u32,
    /// Standard deviation of the unmodeled acceleration, in face sizes per second squared.
    pub acceleration: f32,
    /// Standard deviation of a detection's position and size, in face sizes.
    pub measurement_noise: f32,
    /// The same for boxes measured by the pose estimator.
    pub refined_noise: f32,
    /// The same for boxes that were aligned with the previous frame.
    pub aligned_noise: f32,
    /// Weight of the newest frame in the smoothed yaw and confidence.
    pub smoothing: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            full_scan_every: 12,
            search_scale: 2.0,
            size_tolerance: 1.35,
            max_misses: 6,
            min_hits: 2,
            acceleration: 6.0,
            measurement_noise: 0.06,
            refined_noise: 0.03,
            aligned_noise: 0.003,
            smoothing: 0.35,
        }
    }
}

/// A face followed over several frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackedFace {
    /// Identifier that stays the same for as long as the face is tracked.
    pub id: u64,
    /// Left edge of the filtered face square in image pixels.
    pub x: f32,
    /// Top edge of the filtered face square in image pixels.
    pub y: f32,
    /// Side of the filtered face square in image pixels.
    pub size: f32,
    /// Horizontal velocity of the face center in pixels per second.
    pub vx: f32,
    /// Vertical velocity of the face center in pixels per second.
    pub vy: f32,
    /// Smoothed yaw in degrees, positive when facing the right image border.
    pub yaw_deg: f32,
    /// Smoothed pitch in degrees, positive when looking up; `None` without a [`PoseEstimator`].
    pub pitch_deg: Option<f32>,
    /// In-plane rotation in degrees, positive when tilted clockwise on screen.
    pub roll_deg: f32,
    /// Smoothed landmarks in image pixels, ordered as in [`FaceShape::landmarks`];
    /// `None` without a [`PoseEstimator`].
    pub landmarks: Option<[(f32, f32); LANDMARKS]>,
    /// Coarse viewing direction derived from the smoothed yaw.
    pub view: View,
    /// Smoothed detection confidence in `0..=1`.
    pub confidence: f32,
    /// Consecutive frames without a matching detection; zero when seen in this frame.
    pub misses: u32,
}

/// One tracked face: its filter and smoothed attributes.
struct Track {
    /// Identifier handed out at creation.
    id: u64,
    /// The constant-velocity Kalman filter.
    filter: KalmanFilterType<STATES, f32>,
    /// The position-and-size measurement model.
    measurement: KalmanFilterObservationType<STATES, OBSERVATIONS, f32>,
    /// Exponentially smoothed yaw in degrees.
    yaw_deg: f32,
    /// Appearance of the face when it was last measured, to align the next frame with.
    template: Option<Template>,
    /// Smoothed pose and landmarks, once measured.
    shape: Option<SteadyShape>,
    /// In-plane rotation in degrees at which the face is searched.
    roll_deg: f32,
    /// Exponentially smoothed confidence.
    confidence: f32,
    /// Number of frames with a matching detection.
    hits: u32,
    /// Consecutive frames without a matching detection.
    misses: u32,
}

impl Track {
    /// Starts a track at a detection, at rest and with an uncertain velocity.
    fn new(id: u64, detection: &Detection) -> Self {
        let builder = KalmanFilterBuilder::<STATES, f32>::default();
        let mut filter = builder.build();
        let mut measurement = builder.observations().build::<OBSERVATIONS>();
        let size = detection.size;

        filter.state_vector_mut().apply(|state| {
            state[0] = detection.x + size / 2.0;
            state[1] = detection.y + size / 2.0;
            state[2] = size;
        });
        filter.estimate_covariance_mut().apply(|p| {
            for i in 0..STATES {
                let sigma = if i < 3 { 0.1 * size } else { 2.0 * size };
                p.set_at(i, i, sigma * sigma);
            }
        });
        measurement.observation_matrix_mut().apply(|h| {
            for i in 0..OBSERVATIONS {
                h.set_at(i, i, 1.0);
            }
        });

        Self {
            id,
            filter,
            measurement,
            yaw_deg: detection.yaw_deg,
            template: None,
            shape: None,
            roll_deg: detection.roll_deg,
            confidence: detection.confidence,
            hits: 1,
            misses: 0,
        }
    }

    /// Center x, center y and size of the current estimate.
    fn state(&self) -> (f32, f32, f32) {
        let state = self.filter.state_vector();

        (state[0], state[1], state[2].max(1.0))
    }

    /// The current estimate as an `(x, y, size)` square.
    fn square(&self) -> (f32, f32, f32) {
        let (cx, cy, size) = self.state();

        (cx - size / 2.0, cy - size / 2.0, size)
    }

    /// Advances the estimate by `dt` seconds.
    fn predict(&mut self, dt: f32, config: &Config) {
        let size = self.state().2;
        let spread = config.acceleration * size;

        self.filter.state_transition_mut().apply(|a| {
            for i in 0..STATES {
                a.set_at(i, i, 1.0);
            }

            for i in 0..3 {
                a.set_at(i, i + 3, dt);
            }
        });
        // Discrete white-noise acceleration, uncorrelated between the three axes.
        self.filter.direct_process_noise_mut().apply(|q| {
            for i in 0..3 {
                let spread = if i == 2 { SIZE_CALM * spread } else { spread };
                q.set_at(i, i, 0.25 * dt.powi(4) * spread * spread);
                q.set_at(i, i + 3, 0.5 * dt.powi(3) * spread * spread);
                q.set_at(i + 3, i, 0.5 * dt.powi(3) * spread * spread);
                q.set_at(i + 3, i + 3, dt * dt * spread * spread);
            }
        });
        self.filter.predict();
    }

    /// Folds a matching detection into the estimate.
    fn correct(&mut self, detection: &Detection, config: &Config) {
        let center = (
            detection.x + detection.size / 2.0,
            detection.y + detection.size / 2.0,
        );
        let sigma = config.measurement_noise * detection.size;
        let blend = config.smoothing;

        self.correct_box(center, detection.size, sigma);
        self.roll_deg = detection.roll_deg;
        self.yaw_deg += blend * (detection.yaw_deg - self.yaw_deg);
        self.count_hit(detection, config);
    }

    /// The predicted placement of the face.
    fn placement(&self) -> Placement {
        let (x, y, size) = self.state();

        Placement {
            center: (x, y),
            size,
            roll_deg: self.roll_deg,
        }
    }

    /// Replaces the box and roll of `shape` by ones that move exactly as the image did.
    ///
    /// Returns whether the alignment with the previous frame succeeded; if not, `shape`
    /// is left as the estimator saw it.
    fn steady(&self, image: &GrayImage, shape: &mut FaceShape, dt: f32) -> bool {
        let aligned = self
            .template
            .as_ref()
            .and_then(|template| template.align(image, self.placement()))
            .filter(|aligned| drift(aligned, shape) < MAX_DRIFT);
        let Some(aligned) = aligned else {
            return false;
        };
        let pull = (DRIFT_PULL * dt).min(1.0);
        let toward = |from: f32, to: f32| from + pull * (to - from);
        let blinking = self.shape.as_ref().is_some_and(SteadyShape::is_blinking);
        let roll_pull = if shape.pupils || !blinking {
            ROLL_PULL * dt
        } else {
            0.0
        };

        shape.center = (
            toward(aligned.center.0, shape.center.0),
            toward(aligned.center.1, shape.center.1),
        );
        shape.size = toward(aligned.size, shape.size);
        shape.pose.roll_deg =
            aligned.roll_deg + roll_pull * (shape.pose.roll_deg - aligned.roll_deg);

        true
    }

    /// Folds in a matching detection that was measured again as `shape`, `dt` seconds after the last.
    ///
    /// `noise` is the standard deviation of the measured box in face sizes.
    fn correct_shape(
        &mut self,
        detection: &Detection,
        shape: &FaceShape,
        noise: f32,
        dt: f32,
        config: &Config,
    ) {
        self.correct_box(shape.center, shape.size, noise * shape.size);
        self.roll_deg = shape.pose.roll_deg;

        match &mut self.shape {
            Some(steady) => steady.update(shape, dt),
            None => self.shape = Some(SteadyShape::new(shape)),
        }

        self.count_hit(detection, config);
    }

    /// Notes that the face was seen in this frame.
    fn count_hit(&mut self, detection: &Detection, config: &Config) {
        self.confidence += config.smoothing * (detection.confidence - self.confidence);
        self.hits += 1;
        self.misses = 0;
    }

    /// Corrects position and size with a measured box of standard deviation `sigma`.
    fn correct_box(&mut self, center: (f32, f32), size: f32, sigma: f32) {
        self.measurement
            .measurement_noise_covariance_mut()
            .apply(|r| {
                for i in 0..OBSERVATIONS {
                    r.set_at(i, i, sigma * sigma);
                }
            });
        self.measurement.measurement_vector_mut().apply(|z| {
            z[0] = center.0;
            z[1] = center.1;
            z[2] = size;
        });
        self.filter.correct(&mut self.measurement);
    }

    /// Records a frame without a matching detection.
    fn miss(&mut self, config: &Config) {
        self.misses += 1;
        self.confidence *= 1.0 - config.smoothing;
    }

    /// The roll to search at next: the believed one, or one beside it after a miss.
    fn search_roll(&self) -> f32 {
        let roll = self.roll_deg + RETRY_ROLLS[self.misses as usize % RETRY_ROLLS.len()];

        if roll.abs() < LEVEL_ROLL { 0.0 } else { roll }
    }

    /// The public view of the track.
    fn report(&self) -> TrackedFace {
        let (x, y, size) = self.square();
        let state = self.filter.state_vector();
        let yaw_deg = self
            .shape
            .as_ref()
            .map_or(self.yaw_deg, SteadyShape::yaw_deg);
        let center = (x + size / 2.0, y + size / 2.0);

        TrackedFace {
            id: self.id,
            x,
            y,
            size,
            vx: state[3],
            vy: state[4],
            yaw_deg,
            pitch_deg: self.shape.as_ref().map(SteadyShape::pitch_deg),
            roll_deg: self.roll_deg,
            landmarks: self
                .shape
                .as_ref()
                .map(|shape| shape.landmarks(center, size, self.roll_deg)),
            view: View::from_yaw(yaw_deg),
            confidence: self.confidence,
            misses: self.misses,
        }
    }
}

/// Follows faces across frames, searching locally where it can.
#[derive(Default)]
pub struct Tracker {
    /// Settings.
    config: Config,
    /// Measures matched faces again, if set.
    estimator: Option<PoseEstimator>,
    /// The live tracks.
    tracks: Vec<Track>,
    /// Identifier for the next new track.
    next_id: u64,
    /// Frames since the last full scan.
    since_full_scan: u32,
    /// Index into [`SCAN_ROLLS`] of the next full scan.
    next_roll: usize,
    /// Whether the most recent [`Tracker::step`] scanned the whole frame.
    scanned_fully: bool,
}

impl Tracker {
    /// Creates a tracker with the given settings.
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self {
            config,
            ..Self::default()
        }
    }

    /// Adds a pose estimator, which steadies the boxes and provides pose and landmarks.
    #[must_use]
    pub fn with_estimator(self, estimator: PoseEstimator) -> Self {
        Self {
            estimator: Some(estimator),
            ..self
        }
    }

    /// The settings in use.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Replaces the settings; live tracks are kept.
    pub fn set_config(&mut self, config: Config) {
        self.config = config;
    }

    /// Whether the most recent [`Tracker::step`] scanned the whole frame.
    #[must_use]
    pub fn scanned_fully(&self) -> bool {
        self.scanned_fully
    }

    /// Forgets all tracks.
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.since_full_scan = 0;
        self.next_roll = 0;
    }

    /// Processes the next frame and returns the confirmed faces, most confident first.
    ///
    /// `dt` is the time since the previous frame in seconds. `params` applies to
    /// full scans; local searches derive their size range from the prediction.
    pub fn step(
        &mut self,
        detector: &mut Detector,
        image: &GrayImage,
        params: &Params,
        dt: f32,
    ) -> Vec<TrackedFace> {
        let dt = dt.clamp(1e-3, 0.5);

        for track in &mut self.tracks {
            track.predict(dt, &self.config);
            let found = search_near(detector, image, params, track, &self.config);

            match (found, &self.estimator) {
                (Some(detection), Some(estimator)) => {
                    let mut shape = measure(estimator, image, track, &detection);
                    let noise = if track.steady(image, &mut shape, dt) {
                        self.config.aligned_noise
                    } else {
                        self.config.refined_noise
                    };
                    track.correct_shape(&detection, &shape, noise, dt, &self.config);
                    track.template = Template::new(image, &track.placement());
                }
                (Some(detection), None) => track.correct(&detection, &self.config),
                (None, _) => track.miss(&self.config),
            }
        }

        self.since_full_scan += 1;
        self.scanned_fully =
            self.tracks.is_empty() || self.since_full_scan >= self.config.full_scan_every;

        if self.scanned_fully {
            let roll = SCAN_ROLLS[self.next_roll];
            self.next_roll = (self.next_roll + 1) % SCAN_ROLLS.len();
            self.adopt_new_faces(&scan_frame(detector, image, params, roll));
            self.since_full_scan = 0;
        }

        self.retire_lost(image);
        self.report()
    }

    /// Starts tracks for detections that overlap no existing track.
    ///
    /// A track on a mere part of the detected face, such as a beard, does not count.
    fn adopt_new_faces(&mut self, detections: &[Detection]) {
        for detection in detections {
            let square = (detection.x, detection.y, detection.size);
            let known = self
                .tracks
                .iter()
                .any(|t| iou(t.square(), square) > 0.2 && !is_part(t.square(), square));

            if !known {
                self.tracks.push(Track::new(self.next_id, detection));
                self.next_id += 1;
            }
        }
    }

    /// Drops tracks that were missed too often, left the image, duplicate an older track or
    /// follow a part of a confirmed face.
    fn retire_lost(&mut self, image: &GrayImage) {
        let (width, height) = (image.width() as f32, image.height() as f32);
        let max_misses = self.config.max_misses;

        self.tracks.retain(|track| {
            let (cx, cy, _) = track.state();
            let inside = cx > 0.0 && cy > 0.0 && cx < width && cy < height;

            inside && track.misses <= max_misses
        });

        let mut index = 0;

        while index < self.tracks.len() {
            let square = self.tracks[index].square();
            let shadowed = self.tracks[..index]
                .iter()
                .any(|older| iou(older.square(), square) > 0.5);
            let part = self.tracks.iter().any(|face| {
                face.misses == 0
                    && face.hits >= self.config.min_hits
                    && is_part(square, face.square())
            });

            if shadowed || part {
                self.tracks.remove(index);
            } else {
                index += 1;
            }
        }
    }

    /// The confirmed tracks, most confident first.
    fn report(&self) -> Vec<TrackedFace> {
        let mut faces: Vec<TrackedFace> = self
            .tracks
            .iter()
            .filter(|track| track.hits >= self.config.min_hits)
            .map(Track::report)
            .collect();
        faces.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));

        faces
    }
}

/// Whether the square `inner` covers only a part of the face in the square `outer`.
///
/// The detector takes beards for faces now and then. Of two such boxes on held-out photos,
/// the larger one was always the face.
fn is_part(inner: (f32, f32, f32), outer: (f32, f32, f32)) -> bool {
    let across = (inner.0 + inner.2).min(outer.0 + outer.2) - inner.0.max(outer.0);
    let down = (inner.1 + inner.2).min(outer.1 + outer.2) - inner.1.max(outer.1);
    let shared = across.max(0.0) * down.max(0.0);

    inner.2 < NESTED_SIZE * outer.2 && shared > NESTED_SHARE * inner.2 * inner.2
}

/// Largest difference in position or size between an aligned and an estimated box, in face sizes.
fn drift(aligned: &Placement, shape: &FaceShape) -> f32 {
    let dx = aligned.center.0 - shape.center.0;
    let dy = aligned.center.1 - shape.center.1;

    dx.hypot(dy).max((aligned.size - shape.size).abs()) / shape.size
}

/// Measures a matched face with the pose estimator.
///
/// The prediction is a calmer starting point than the detection, whose box jumps
/// between window positions, but after a surprise only the detection is right.
fn measure(
    estimator: &PoseEstimator,
    image: &GrayImage,
    track: &Track,
    detection: &Detection,
) -> FaceShape {
    let found = (detection.x, detection.y, detection.size);
    let predicted = track.square();

    if track.misses == 0 && iou(predicted, found) > TRUSTED_IOU {
        estimator.estimate(image, predicted, track.roll_deg)
    } else {
        estimator.estimate(image, found, detection.roll_deg)
    }
}

/// Searches the whole frame for faces tilted by about `roll_deg`.
fn scan_frame(
    detector: &mut Detector,
    image: &GrayImage,
    params: &Params,
    roll_deg: f32,
) -> Vec<Detection> {
    if roll_deg == 0.0 {
        return detector.detect(image, params);
    }

    let (width, height) = (image.width() as f32, image.height() as f32);
    let (sin, cos) = roll_deg.to_radians().sin_cos();
    let (sin, cos) = (sin.abs(), cos.abs());
    let bounds = (width * cos + height * sin, width * sin + height * cos);

    detector.detect_rolled(image, (width / 2.0, height / 2.0), bounds, roll_deg, params)
}

/// Searches the region around a track's prediction and returns the best matching detection.
///
/// A coarse search finds most faces at a third of the cost; only if it fails, every
/// window position is tried.
fn search_near(
    detector: &mut Detector,
    image: &GrayImage,
    params: &Params,
    track: &Track,
    config: &Config,
) -> Option<Detection> {
    let (cx, cy, size) = track.state();
    let extent = config.search_scale * size;
    let predicted = track.square();

    [2, 1].into_iter().find_map(|step| {
        let local = Params {
            min_size: (size / config.size_tolerance).max(f32::from(detector.model().window)),
            max_size: size * config.size_tolerance,
            scale_factor: 1.1,
            step,
            ..*params
        };

        detector
            .detect_rolled(
                image,
                (cx, cy),
                (extent, extent),
                track.search_roll(),
                &local,
            )
            .into_iter()
            .filter(|d| iou(predicted, (d.x, d.y, d.size)) > 0.25)
            .max_by(|a, b| a.confidence.total_cmp(&b.confidence))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A detection of the given square with full confidence.
    fn detection(x: f32, y: f32, size: f32) -> Detection {
        Detection {
            x,
            y,
            size,
            confidence: 1.0,
            score: 1.0,
            view: View::Frontal,
            yaw_deg: 0.0,
            roll_deg: 0.0,
            neighbors: 3,
        }
    }

    /// After a miss the search moves to a neighboring roll, and a hit there is adopted.
    #[test]
    fn recovers_roll_after_miss() {
        let config = Config::default();
        let mut track = Track::new(0, &detection(100.0, 100.0, 50.0));
        assert!(track.search_roll().abs() < f32::EPSILON);

        track.miss(&config);
        let tilted = Detection {
            roll_deg: track.search_roll(),
            ..detection(100.0, 100.0, 50.0)
        };
        track.correct(&tilted, &config);

        assert!((track.report().roll_deg - 20.0).abs() < 1e-3);
        assert!((track.search_roll() - 20.0).abs() < 1e-3);
    }

    /// A face replaces the track on its beard, and the beard is not picked up again.
    #[test]
    fn face_replaces_its_beard() {
        let image = GrayImage::new(400, 400, vec![0; 160_000]).unwrap();
        let (face, beard) = (
            detection(100.0, 100.0, 100.0),
            detection(120.0, 145.0, 60.0),
        );
        let mut tracker = Tracker::default();

        tracker.adopt_new_faces(&[beard]);
        tracker.adopt_new_faces(&[face]);
        tracker.tracks[1].count_hit(&face, &Config::default());
        tracker.retire_lost(&image);
        tracker.adopt_new_faces(&[beard]);
        tracker.retire_lost(&image);

        let sizes: Vec<f32> = tracker.tracks.iter().map(|t| t.state().2).collect();
        assert_eq!(sizes.len(), 1);
        assert!((sizes[0] - 100.0).abs() < 1.0);
    }

    /// A track fed with a steadily moving face learns its velocity and predicts ahead.
    #[test]
    fn learns_velocity() {
        let config = Config::default();
        let mut track = Track::new(0, &detection(100.0, 100.0, 50.0));

        for frame in 1..=20 {
            track.predict(0.1, &config);
            track.correct(&detection(100.0 + 5.0 * frame as f32, 100.0, 50.0), &config);
        }

        let velocity = track.report().vx;
        assert!((velocity - 50.0).abs() < 8.0, "velocity {velocity}");

        track.predict(0.1, &config);
        let (cx, _, size) = track.state();
        assert!((cx - 230.0).abs() < 4.0, "center {cx}");
        assert!((size - 50.0).abs() < 2.0);
    }
}
