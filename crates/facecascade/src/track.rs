//! Frame-to-frame face tracking with one Kalman filter per face.
//!
//! Scanning the whole frame at every scale is wasted work once a face has been
//! found: it will be close to where it was. The [`Tracker`] predicts each face
//! with a constant-velocity model and only searches a small region around the
//! prediction at about the predicted size. A full scan runs every few frames to
//! pick up new faces, and whenever nothing is being tracked.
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

use crate::detect::{Detection, Detector, Params, View};
use crate::gray::GrayImage;
use crate::nms::iou;

/// Filter states: center x, center y, size and their rates of change per second.
const STATES: usize = 6;

/// Observed quantities: center x, center y and size.
const OBSERVATIONS: usize = 3;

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
        let sigma = config.measurement_noise * detection.size;
        let blend = config.smoothing;

        self.measurement
            .measurement_noise_covariance_mut()
            .apply(|r| {
                for i in 0..OBSERVATIONS {
                    r.set_at(i, i, sigma * sigma);
                }
            });
        self.measurement.measurement_vector_mut().apply(|z| {
            z[0] = detection.x + detection.size / 2.0;
            z[1] = detection.y + detection.size / 2.0;
            z[2] = detection.size;
        });
        self.filter.correct(&mut self.measurement);

        self.yaw_deg += blend * (detection.yaw_deg - self.yaw_deg);
        self.confidence += blend * (detection.confidence - self.confidence);
        self.hits += 1;
        self.misses = 0;
    }

    /// Records a frame without a matching detection.
    fn miss(&mut self, config: &Config) {
        self.misses += 1;
        self.confidence *= 1.0 - config.smoothing;
    }

    /// The public view of the track.
    fn report(&self) -> TrackedFace {
        let (x, y, size) = self.square();
        let state = self.filter.state_vector();

        TrackedFace {
            id: self.id,
            x,
            y,
            size,
            vx: state[3],
            vy: state[4],
            yaw_deg: self.yaw_deg,
            view: View::from_yaw(self.yaw_deg),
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
    /// The live tracks.
    tracks: Vec<Track>,
    /// Identifier for the next new track.
    next_id: u64,
    /// Frames since the last full scan.
    since_full_scan: u32,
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

            match found {
                Some(detection) => track.correct(&detection, &self.config),
                None => track.miss(&self.config),
            }
        }

        self.since_full_scan += 1;
        self.scanned_fully =
            self.tracks.is_empty() || self.since_full_scan >= self.config.full_scan_every;

        if self.scanned_fully {
            self.adopt_new_faces(&detector.detect(image, params));
            self.since_full_scan = 0;
        }

        self.retire_lost(image);
        self.report()
    }

    /// Starts tracks for detections that overlap no existing track.
    fn adopt_new_faces(&mut self, detections: &[Detection]) {
        for detection in detections {
            let square = (detection.x, detection.y, detection.size);
            let known = self.tracks.iter().any(|t| iou(t.square(), square) > 0.2);

            if !known {
                self.tracks.push(Track::new(self.next_id, detection));
                self.next_id += 1;
            }
        }
    }

    /// Drops tracks that were missed too often, left the image or duplicate a stronger track.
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

            if shadowed {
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

/// Searches the region around a track's prediction and returns the best matching detection.
fn search_near(
    detector: &mut Detector,
    image: &GrayImage,
    params: &Params,
    track: &Track,
    config: &Config,
) -> Option<Detection> {
    let (cx, cy, size) = track.state();
    let half = 0.5 * config.search_scale * size;
    let left = (cx - half).max(0.0) as usize;
    let top = (cy - half).max(0.0) as usize;
    let right = ((cx + half) as usize).min(image.width());
    let bottom = ((cy + half) as usize).min(image.height());

    if right <= left || bottom <= top {
        return None;
    }

    let local = Params {
        min_size: (size / config.size_tolerance).max(f32::from(detector.model().window)),
        max_size: size * config.size_tolerance,
        scale_factor: 1.1,
        step: 1,
        ..*params
    };
    let predicted = track.square();

    detector
        .detect_in(image, (left, top, right - left, bottom - top), &local)
        .into_iter()
        .filter(|d| iou(predicted, (d.x, d.y, d.size)) > 0.25)
        .max_by(|a, b| a.confidence.total_cmp(&b.confidence))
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
            neighbors: 3,
        }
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
