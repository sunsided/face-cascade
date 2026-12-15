//! Smoothing that is calm for a still head and quick for a moving one.

use crate::pose::{FaceShape, HeadPose, LANDMARKS};

/// Cutoff frequency in hertz for a value at rest. Lower is calmer.
const REST_CUTOFF: f32 = 0.4;

/// Number of leading landmarks that are eyes.
const EYES: usize = 2;

/// Seconds without located pupils, as in a blink, during which the eyes are held in place.
const BLINK: f32 = 0.5;

/// Cutoff frequency in hertz for the estimate of a value's speed.
const SPEED_CUTOFF: f32 = 1.0;

/// Degrees of head rotation that count as much as a landmark shift by one face size.
const DEGREES_PER_UNIT: f32 = 100.0;

/// Increase of the cutoff frequency per unit and second of speed. Higher lags less.
const SPEED_GAIN: f32 = 6.0;

/// A One Euro filter: a low-pass filter whose cutoff frequency rises with the speed.
///
/// See Casiez et al., "1 € Filter: A Simple Speed-based Low-pass Filter for Noisy
/// Input in Interactive Systems", CHI 2012.
#[derive(Debug, Clone, Copy)]
struct OneEuro {
    /// The smoothed value.
    value: f32,
    /// The smoothed speed in units per second.
    speed: f32,
}

impl OneEuro {
    /// Starts at rest at `value`.
    fn new(value: f32) -> Self {
        Self { value, speed: 0.0 }
    }

    /// Folds in a measurement taken `dt` seconds after the previous one.
    fn update(&mut self, measured: f32, dt: f32) {
        let change = measured - self.value;
        self.speed += blend(SPEED_CUTOFF, dt) * (change / dt - self.speed);
        self.value += blend(REST_CUTOFF + SPEED_GAIN * self.speed.abs(), dt) * change;
    }
}

/// Weight of a new sample in a first-order low-pass filter with the given cutoff in hertz.
fn blend(cutoff: f32, dt: f32) -> f32 {
    let x = core::f32::consts::TAU * cutoff * dt;

    x / (x + 1.0)
}

/// Smoothed yaw, pitch and landmarks of one face.
///
/// Landmarks are filtered relative to the upright face box, so that a head moving
/// through the image without turning does not disturb them.
#[derive(Debug, Clone)]
pub struct SteadyShape {
    /// Yaw and pitch in units of [`DEGREES_PER_UNIT`].
    angles: [OneEuro; 2],
    /// Offsets of the landmarks from the box center in box sides.
    landmarks: [[OneEuro; 2]; LANDMARKS],
    /// Seconds since the pupils were last located; starts beyond [`BLINK`].
    without_pupils: f32,
}

impl SteadyShape {
    /// Starts with a first measurement.
    pub fn new(shape: &FaceShape) -> Self {
        Self {
            angles: scaled_angles(&shape.pose).map(OneEuro::new),
            landmarks: relative_landmarks(shape).map(|place| place.map(OneEuro::new)),
            without_pupils: if shape.pupils { 0.0 } else { BLINK },
        }
    }

    /// Folds in a measurement taken `dt` seconds after the previous one.
    pub fn update(&mut self, shape: &FaceShape, dt: f32) {
        for (filter, angle) in self.angles.iter_mut().zip(scaled_angles(&shape.pose)) {
            filter.update(angle, dt);
        }

        self.without_pupils = if shape.pupils {
            0.0
        } else {
            self.without_pupils + dt
        };
        let held = if self.is_blinking() { EYES } else { 0 };
        let places = self.landmarks.iter_mut().zip(relative_landmarks(shape));

        for (filters, offsets) in places.skip(held) {
            for (filter, offset) in filters.iter_mut().zip(offsets) {
                filter.update(offset, dt);
            }
        }
    }

    /// Whether the pupils disappeared only a moment ago, so that their last place still counts.
    pub fn is_blinking(&self) -> bool {
        self.without_pupils > 0.0 && self.without_pupils < BLINK
    }

    /// The smoothed yaw in degrees.
    pub fn yaw_deg(&self) -> f32 {
        self.angles[0].value * DEGREES_PER_UNIT
    }

    /// The smoothed pitch in degrees.
    pub fn pitch_deg(&self) -> f32 {
        self.angles[1].value * DEGREES_PER_UNIT
    }

    /// The smoothed landmarks in image coordinates for a face box with this center, size and roll.
    pub fn landmarks(
        &self,
        center: (f32, f32),
        size: f32,
        roll_deg: f32,
    ) -> [(f32, f32); LANDMARKS] {
        let (sin, cos) = roll_deg.to_radians().sin_cos();

        self.landmarks.map(|[u, v]| {
            (
                center.0 + (u.value * cos - v.value * sin) * size,
                center.1 + (u.value * sin + v.value * cos) * size,
            )
        })
    }
}

/// Yaw and pitch of a pose in units of [`DEGREES_PER_UNIT`].
fn scaled_angles(pose: &HeadPose) -> [f32; 2] {
    [pose.yaw_deg, pose.pitch_deg].map(|angle| angle / DEGREES_PER_UNIT)
}

/// Landmark offsets from the box center along the upright box axes, in box sides.
fn relative_landmarks(shape: &FaceShape) -> [[f32; 2]; LANDMARKS] {
    let (sin, cos) = shape.pose.roll_deg.to_radians().sin_cos();

    shape.landmarks.map(|(x, y)| {
        let (dx, dy) = (
            (x - shape.center.0) / shape.size,
            (y - shape.center.1) / shape.size,
        );

        [dx * cos + dy * sin, dy * cos - dx * sin]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shape at the origin with the given yaw and roll and a nose to the upright right.
    fn shape(yaw_deg: f32, roll_deg: f32) -> FaceShape {
        let (sin, cos) = roll_deg.to_radians().sin_cos();

        FaceShape {
            pose: HeadPose {
                yaw_deg,
                roll_deg,
                ..HeadPose::default()
            },
            center: (0.0, 0.0),
            size: 10.0,
            landmarks: [(2.0 * cos, 2.0 * sin); LANDMARKS],
            pupils: true,
        }
    }

    /// A short loss of the pupils holds the eyes but not the nose; a long one does not.
    #[test]
    fn holds_eyes_in_a_blink() {
        let mut steady = SteadyShape::new(&shape(0.0, 0.0));
        let blink = FaceShape {
            landmarks: [(4.0, 0.0); LANDMARKS],
            pupils: false,
            ..shape(0.0, 0.0)
        };
        let eye_and_nose = |steady: &SteadyShape| {
            let places = steady.landmarks((0.0, 0.0), 10.0, 0.0);
            (places[0].0, places[2].0)
        };

        steady.update(&blink, 0.1);
        let (eye, nose) = eye_and_nose(&steady);
        assert!((eye - 2.0).abs() < 1e-4 && nose > 2.1);

        (0..60).for_each(|_| steady.update(&blink, 0.1));
        assert!(eye_and_nose(&steady).0 > 3.0);
    }

    /// Landmarks come back where they were measured, and move, scale and turn with the box.
    #[test]
    fn landmarks_follow_the_box() {
        let steady = SteadyShape::new(&shape(0.0, 30.0));
        let (x, y) = steady.landmarks((100.0, 50.0), 20.0, 90.0)[0];

        assert!((x - 100.0).abs() < 1e-3 && (y - 54.0).abs() < 1e-3);
    }

    /// Alternating noise is mostly suppressed, while a steady turn is followed closely.
    #[test]
    fn calm_at_rest_and_quick_in_motion() {
        let dt = 1.0 / 30.0;
        let mut still = SteadyShape::new(&shape(0.0, 0.0));
        let mut turning = still.clone();

        for frame in 1..=60 {
            let noise = if frame % 2 == 0 { 2.0 } else { -2.0 };
            still.update(&shape(noise, 0.0), dt);
            turning.update(&shape(frame as f32, 0.0), dt);
        }

        assert!(still.yaw_deg().abs() < 1.0);
        assert!((turning.yaw_deg() - 60.0).abs() < 4.0);
    }
}
