//! Fast multi-view face detection with boosted Haar cascades.
//!
//! The detector follows the classic Viola-Jones recipe (integral images, Haar-like
//! features, a rejection cascade trained by boosting) with four changes that matter
//! in practice:
//!
//! - features are rectangle sums not only over the gray image but also over its
//!   gradient magnitude and six gradient orientation channels, which are far less
//!   sensitive to lighting;
//! - weak learners are look-up tables over a binned feature value (Real `AdaBoost`),
//!   which need far fewer features than decision stumps;
//! - the score accumulates over the whole cascade and every weak learner carries its
//!   own rejection threshold (a soft cascade), so most windows die after a handful
//!   of features and the survivors come with a meaningful score;
//! - a shared root cascade feeds one branch cascade per head pose. Left-facing poses
//!   reuse the right-facing branches with mirrored features.
//!
//! ```mermaid
//! flowchart LR
//!   frame[gray frame] --> pyr[image pyramid]
//!   pyr --> int[integral images of gray and gradient channels]
//!   int --> root[root cascade: any face?]
//!   root --> f[frontal]
//!   root --> h[half profile, both sides]
//!   root --> p[profile, both sides]
//!   f & h & p --> nms[cluster and merge]
//!   nms --> out[boxes with confidence and yaw]
//! ```
//!
//! Everything is plain safe Rust on `u8` gray images. There is no dependency on
//! `OpenCV`, a GPU or threads, so the same code runs natively and in WebAssembly.
//!
//! # Examples
//!
//! ```no_run
//! use facecascade::{Detector, GrayImage, Model, Params};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model = Model::from_bytes(&std::fs::read("models/default.fcm")?)?;
//! let mut detector = Detector::new(model);
//! let frame = GrayImage::from_rgba(640, 480, &vec![0u8; 640 * 480 * 4])?;
//!
//! for face in detector.detect(&frame, &Params::default()) {
//!     println!("{:?} at ({}, {}), confidence {}", face.view, face.x, face.y, face.confidence);
//! }
//! # Ok(())
//! # }
//! ```

mod align;
mod compiled;
mod detect;
pub mod eyes;
mod feature;
mod fixed;
mod gray;
mod integral;
mod model;
mod nms;
pub mod pose;
mod pupils;
mod steady;
pub mod track;

pub use compiled::{CompiledCascade, CompiledFeature};
pub use detect::{Candidate, Detection, Detector, Params, View};
pub use feature::{Feature, Rect};
pub use fixed::{
    FixedCascade, FixedWeak, MAX_WINDOW, SCORE_ONE, on_score_grid, quantize, score_from_f32,
    score_to_f32,
};
pub use gray::{GrayImage, ImageError};
pub use integral::{CHANNELS, GRAY, Integral, Layout, MAGNITUDE, ORIENTATIONS};
pub use model::{BINS, Branch, Calibration, Cascade, Model, ModelError, Pose, Weak};
pub use nms::{iou, merge_candidates};
