//! The `eval` subcommand: end-to-end recall and false positives on held-out images.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use facecascade::{Detection, Detector, GrayImage, Model, Params, iou};
use rayon::prelude::*;

use crate::cli::load_model;
use crate::dataset::{Dataset, EvalFace, EvalImage};

/// Overlap from which a detection counts as having found a face.
const MATCH_IOU: f32 = 0.4;

/// Overlap from which a detection near a face is at least not a false positive.
const NEAR_IOU: f32 = 0.2;

/// Arguments of the `eval` subcommand.
#[derive(Debug, clap::Args)]
pub struct Args {
    /// Model file to evaluate.
    #[arg(long, default_value = "models/default.fcm")]
    model: PathBuf,
    /// The `val.fcd` written by `prepare`.
    #[arg(long, default_value = "data/val.fcd")]
    data: PathBuf,
    /// The WIDER `images` directory.
    #[arg(long)]
    images: PathBuf,
    /// Smallest face side to search for and to count as required, in pixels.
    #[arg(long, default_value_t = 48.0)]
    min_size: f32,
    /// Evaluate at most this many images.
    #[arg(long, default_value_t = 400)]
    limit: usize,
    /// Minimum number of merged windows per detection.
    #[arg(long, default_value_t = 2)]
    min_neighbors: u32,
}

/// How one detection or one required face turned out.
#[derive(Debug, Clone, Copy)]
enum Outcome {
    /// A required face found with this confidence; yaw truth and estimate attached.
    Found {
        /// Confidence of the matching detection.
        confidence: f32,
        /// Annotated yaw in degrees.
        truth: f32,
        /// Detected yaw in degrees.
        estimate: f32,
    },
    /// A required face with this yaw that no detection matched.
    Missed {
        /// Annotated yaw in degrees.
        truth: f32,
    },
    /// A detection with this confidence far from every annotated face.
    False {
        /// Confidence of the detection.
        confidence: f32,
    },
}

/// Implements the `eval` subcommand.
///
/// # Errors
///
/// Fails if the model, the data or an image cannot be loaded.
pub fn run(args: &Args) -> anyhow::Result<()> {
    let model = load_model(&args.model)?;
    let data = Dataset::load(&args.data)?;
    let images: Vec<&EvalImage> = data.eval.iter().take(args.limit).collect();

    let results: Vec<(Vec<Outcome>, Duration)> = images
        .par_iter()
        .map(|image| evaluate_image(args, &model, image))
        .collect::<anyhow::Result<_>>()?;
    let total: Duration = results.iter().map(|r| r.1).sum();
    let outcomes: Vec<Outcome> = results.into_iter().flat_map(|r| r.0).collect();

    println!(
        "{} images, {:.1?} per image",
        images.len(),
        total / images.len().max(1) as u32
    );
    println!("conf   recall  frontal  half  profile  fp/image  yaw-err");

    for threshold in [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99] {
        print_row(&outcomes, threshold, images.len());
    }

    Ok(())
}

/// Runs the detector on one image and classifies detections and faces.
fn evaluate_image(
    args: &Args,
    model: &Model,
    image: &EvalImage,
) -> anyhow::Result<(Vec<Outcome>, Duration)> {
    let picture = image::open(args.images.join(&image.path))?.to_luma8();
    let gray = GrayImage::new(
        picture.width() as usize,
        picture.height() as usize,
        picture.into_raw(),
    )?;
    let mut detector = Detector::new(model.clone());
    let params = Params {
        min_size: args.min_size * 0.8,
        min_confidence: 0.0,
        min_neighbors: args.min_neighbors,
        ..Params::default()
    };

    let start = Instant::now();
    let detections = detector.detect(&gray, &params);
    let elapsed = start.elapsed();

    Ok((classify(&detections, &image.faces, args.min_size), elapsed))
}

/// Matches detections to faces, strongest detection first.
fn classify(detections: &[Detection], faces: &[EvalFace], min_size: f32) -> Vec<Outcome> {
    let mut taken = vec![false; faces.len()];
    let mut outcomes = Vec::new();

    for detection in detections {
        let square = (detection.x, detection.y, detection.size);
        let overlap =
            |face: &EvalFace| iou(square, (face.square[0], face.square[1], face.square[2]));
        let best = (0..faces.len())
            .filter(|&i| !taken[i])
            .max_by(|&a, &b| overlap(&faces[a]).total_cmp(&overlap(&faces[b])));

        match best.filter(|&i| overlap(&faces[i]) >= MATCH_IOU) {
            Some(index) => {
                taken[index] = true;

                if let Some(truth) = required_yaw(&faces[index], min_size) {
                    outcomes.push(Outcome::Found {
                        confidence: detection.confidence,
                        truth,
                        estimate: detection.yaw_deg,
                    });
                }
            }
            None if faces.iter().all(|face| overlap(face) < NEAR_IOU) => {
                outcomes.push(Outcome::False {
                    confidence: detection.confidence,
                });
            }
            None => {}
        }
    }

    for (face, _) in faces.iter().zip(&taken).filter(|(_, taken)| !**taken) {
        if let Some(truth) = required_yaw(face, min_size) {
            outcomes.push(Outcome::Missed { truth });
        }
    }

    outcomes
}

/// Yaw of a face if it must be found: annotated, upright and at least `min_size` large.
fn required_yaw(face: &EvalFace, min_size: f32) -> Option<f32> {
    face.yaw_deg
        .filter(|_| face.required && face.square[2] >= min_size)
}

/// Prints recall, false positives and yaw error at one confidence threshold.
fn print_row(outcomes: &[Outcome], threshold: f32, images: usize) {
    // Found and total faces overall and for |yaw| below 25, below 55 and above.
    let mut found = [0u32; 4];
    let mut total = [0u32; 4];
    let mut false_positives = 0u32;
    let mut yaw_error = 0.0f32;
    let class = |yaw: f32| {
        if yaw.abs() < 25.0 {
            1
        } else if yaw.abs() < 55.0 {
            2
        } else {
            3
        }
    };

    for outcome in outcomes {
        match *outcome {
            Outcome::Found {
                confidence,
                truth,
                estimate,
            } => {
                total[0] += 1;
                total[class(truth)] += 1;

                if confidence >= threshold {
                    found[0] += 1;
                    found[class(truth)] += 1;
                    yaw_error += (truth - estimate).abs();
                }
            }
            Outcome::Missed { truth } => {
                total[0] += 1;
                total[class(truth)] += 1;
            }
            Outcome::False { confidence } => false_positives += u32::from(confidence >= threshold),
        }
    }

    let rate = |i: usize| f64::from(found[i]) / f64::from(total[i].max(1));
    println!(
        "{threshold:<5.2}  {:.3}   {:.3}    {:.3} {:.3}    {:<8.3}  {:.1}   (n = {} / {} / {})",
        rate(0),
        rate(1),
        rate(2),
        rate(3),
        f64::from(false_positives) / images.max(1) as f64,
        yaw_error / found[0].max(1) as f32,
        total[1],
        total[2],
        total[3]
    );
}
