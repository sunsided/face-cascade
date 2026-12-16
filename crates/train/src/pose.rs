//! The `train-pose` subcommand: fits the head pose and landmark estimator.
//!
//! The network is a plain multilayer perceptron trained with Adam on a robust loss.
//! Yaw, pitch and roll labels come from the five facial landmarks.

mod network;

use std::path::PathBuf;

use facecascade::GrayImage;
use facecascade::pose::{LANDMARKS, OUTPUTS, features};
use rayon::prelude::*;

use crate::degrade::{between, degrade, relight};
use crate::patch::{Cut, Mips, WINDOW};
use crate::pose::network::{Example, Trainer};
use crate::prepare::{clear, load_gray};
use crate::wider::{Face, Labels, join_quality, read_labels};

/// Largest roll error in degrees the estimator learns to correct.
const MAX_RESIDUAL_ROLL: f32 = 22.0;

/// Faces tilted further than this, in degrees, are left out because their labels are doubtful.
const MAX_ROLL: f32 = 70.0;

/// Pitch in degrees from which a face gets [`NOD_COPIES`] instead of [`COPIES`].
const STRONG_NOD_DEG: f32 = 15.0;

/// Jittered copies per training face.
const COPIES: usize = 4;

/// Jittered copies per training face that looks up or down.
const NOD_COPIES: usize = 10;

/// Share of the copies that go through the camera simulation.
const DEGRADED_SHARE: f32 = 0.4;

/// Share of the copies that are lit from one side.
///
/// Shading looks much like a turned head, so the network has to see plenty of it.
const RELIT_SHARE: f32 = 0.5;

/// Arguments of the `train-pose` subcommand.
#[derive(Debug, clap::Args)]
pub struct Args {
    /// The WIDER `images` directory that contains the event folders.
    #[arg(long)]
    images: PathBuf,
    /// The `label.txt` with boxes and landmarks.
    #[arg(long)]
    labels: PathBuf,
    /// The original `wider_face_train_bbx_gt.txt`; blurred, occluded and invalid faces are then skipped.
    #[arg(long)]
    attributes: Option<PathBuf>,
    /// Where to write the estimator.
    #[arg(long, default_value = "models/pose.fcm")]
    out: PathBuf,
    /// Faces with a shorter box side are not used.
    #[arg(long, default_value_t = 40.0)]
    min_face: f32,
    /// Every n-th image is held out; use the value given to `prepare`.
    #[arg(long, default_value_t = 10)]
    val_every: usize,
    /// Passes over the training data.
    #[arg(long, default_value_t = 24)]
    epochs: usize,
}

/// Implements the `train-pose` subcommand.
///
/// # Errors
///
/// Fails if the labels cannot be read or the estimator cannot be written. Images
/// that fail to decode are skipped with a warning.
pub fn run(args: &Args) -> anyhow::Result<()> {
    let mut labels = read_labels(&args.labels)?;

    if let Some(attributes) = &args.attributes {
        join_quality(&mut labels, attributes)?;
    }

    let train = collect(args, &labels, false);
    let validation = collect(args, &labels, true);
    println!(
        "{} training, {} held-out patches",
        train.len(),
        validation.len()
    );

    let mut trainer = Trainer::new(&train);

    for epoch in 0..args.epochs {
        trainer.epoch(&train, epoch as f32 / args.epochs as f32);
    }

    let estimator = trainer.finish();
    report(&validation, |x| estimator.run(x));
    std::fs::write(&args.out, estimator.to_bytes())?;
    println!("wrote {}", args.out.display());

    Ok(())
}

/// Cuts the examples of the training or the held-out images.
fn collect(args: &Args, labels: &[Labels], held_out: bool) -> Vec<Example> {
    labels
        .par_iter()
        .enumerate()
        .filter(|(index, _)| index.is_multiple_of(args.val_every) == held_out)
        .flat_map_iter(|(index, image)| image_examples(args, image, held_out, index as u64))
        .collect()
}

/// Cuts the examples of all suitable faces in one image.
fn image_examples(args: &Args, labels: &Labels, held_out: bool, seed: u64) -> Vec<Example> {
    let faces: Vec<&Face> = labels
        .faces
        .iter()
        .filter(|face| clear(face, args.min_face))
        .collect();

    if faces.is_empty() {
        return Vec::new();
    }

    let gray = match load_gray(&args.images.join(&labels.path)) {
        Ok(gray) => gray,
        Err(error) => {
            eprintln!("skipping {}: {error}", labels.path);
            return Vec::new();
        }
    };
    let mips = Mips::new(gray);
    let mut rng = fastrand::Rng::with_seed(seed);

    faces
        .into_iter()
        .flat_map(|face| face_examples(&mips, face, held_out, &mut rng))
        .collect()
}

/// Cuts jittered copies of one face, alternating between it and its mirror image.
///
/// The jitter matches how far detector boxes and the believed roll are typically off.
fn face_examples(
    mips: &Mips,
    face: &Face,
    held_out: bool,
    rng: &mut fastrand::Rng,
) -> Vec<Example> {
    let Some((angles, landmarks)) = angles(face).zip(face.landmarks) else {
        return Vec::new();
    };
    let (_, pitch, roll) = angles;
    let (cx, cy, side) = face.square();
    let copies = match (held_out, pitch.abs() > STRONG_NOD_DEG) {
        (true, _) => 1,
        (false, true) => NOD_COPIES,
        (false, false) => COPIES,
    };

    (0..copies)
        .map(|copy| {
            let residual = between(rng, -MAX_RESIDUAL_ROLL, MAX_RESIDUAL_ROLL);
            let cut = Cut {
                cx: cx + between(rng, -0.07, 0.07) * side,
                cy: cy + between(rng, -0.07, 0.07) * side,
                side: side * between(rng, 0.9, 1.12),
                angle: (roll - residual).to_radians(),
                mirror: copy % 2 == 1,
            };
            let mut pixels = cut_patch(mips, &cut);

            if !held_out && rng.f32() < RELIT_SHARE {
                pixels = relight(&pixels, rng);
            }

            if !held_out && rng.f32() < DEGRADED_SHARE {
                pixels = degrade(&pixels, rng);
            }

            Example {
                input: features(&pixels),
                target: target(&cut, angles, (cx, cy, side), &landmarks),
            }
        })
        .collect()
}

/// Wanted network outputs for a patch cut as `cut` from a face with the given true
/// `angles`, `square` (center x, center y, side) and landmarks.
fn target(
    cut: &Cut,
    angles: (f32, f32, f32),
    square: (f32, f32, f32),
    landmarks: &[[f32; 2]; LANDMARKS],
) -> [f32; OUTPUTS] {
    /// Landmark that takes the place of each landmark in the mirror image.
    const MIRRORED: [usize; LANDMARKS] = [1, 0, 2, 4, 3];

    let flip = if cut.mirror { -1.0 } else { 1.0 };
    let (sin, cos) = cut.angle.sin_cos();
    let in_patch = |x: f32, y: f32| {
        let (dx, dy) = ((x - cut.cx) / cut.side, (y - cut.cy) / cut.side);
        [flip * (dx * cos + dy * sin), dy * cos - dx * sin]
    };
    let mut target = [0.0; OUTPUTS];
    target[0] = flip * angles.0;
    target[1] = angles.1;
    target[2] = flip * (angles.2 - cut.angle.to_degrees());
    target[3..5].copy_from_slice(&in_patch(square.0, square.1));
    target[5] = (square.2 / cut.side).ln();

    for (index, place) in target[6..].as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let source = if cut.mirror { MIRRORED[index] } else { index };
        let [x, y] = landmarks[source];
        *place = in_patch(x, y);
    }

    target
}

/// Yaw, pitch and clockwise roll of a face in degrees, if its landmarks are plausible.
fn angles(face: &Face) -> Option<(f32, f32, f32)> {
    let roll = -face.roll_deg()?;

    (roll.abs() <= MAX_ROLL).then_some((face.yaw_deg()?, face.pitch_deg()?, roll))
}

/// Cuts a patch as an image of its own.
fn cut_patch(mips: &Mips, cut: &Cut) -> GrayImage {
    let mut pixels = Vec::new();
    mips.cut(cut, &mut pixels);

    GrayImage::new(WINDOW, WINDOW, pixels).expect("a cut yields one window of pixels")
}

/// Names of the outputs for the report; angles in degrees, the rest in box sides.
const OUTPUT_NAMES: [&str; OUTPUTS] = [
    "yaw",
    "pitch",
    "roll",
    "box x",
    "box y",
    "log size",
    "left eye x",
    "left eye y",
    "right eye x",
    "right eye y",
    "nose x",
    "nose y",
    "left mouth x",
    "left mouth y",
    "right mouth x",
    "right mouth y",
];

/// Prints median errors and how strongly extreme pitches are pulled toward level.
fn report(examples: &[Example], run: impl Fn(&[f32]) -> Vec<f32>) {
    let outputs: Vec<Vec<f32>> = examples.iter().map(|e| run(&e.input)).collect();

    for (angle, name) in OUTPUT_NAMES.iter().enumerate() {
        let mut errors: Vec<f32> = examples
            .iter()
            .zip(&outputs)
            .map(|(example, output)| (example.target[angle] - output[angle]).abs())
            .collect();
        errors.sort_by(f32::total_cmp);
        let at = |share: f32| errors[(share * (errors.len() - 1) as f32) as usize];
        println!(
            "{name:<10} error: median {:.3}, 90 % below {:.3}",
            at(0.5),
            at(0.9)
        );
    }

    for (low, high) in [
        (-60.0, -25.0),
        (-25.0, -10.0),
        (-10.0, 10.0),
        (10.0, 25.0),
        (25.0, 61.0),
    ] {
        let estimates: Vec<f32> = examples
            .iter()
            .zip(&outputs)
            .filter(|(example, _)| (low..high).contains(&example.target[1]))
            .map(|(_, output)| output[1])
            .collect();
        let mean = estimates.iter().sum::<f32>() / estimates.len().max(1) as f32;
        println!(
            "pitch {low:>3} to {high:>3}: mean estimate {mean:+.1} (n = {})",
            estimates.len()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cut off by a known amount yields that amount as target, also in the mirror image.
    #[test]
    fn targets_undo_the_jitter() {
        let marks = [
            [40.0, 40.0],
            [60.0, 40.0],
            [50.0, 50.0],
            [42.0, 60.0],
            [58.0, 60.0],
        ];
        let mut cut = Cut {
            cx: 45.0,
            cy: 50.0,
            side: 50.0,
            angle: 0.0,
            mirror: false,
        };
        let plain = target(&cut, (10.0, 5.0, 4.0), (50.0, 50.0, 50.0), &marks);
        cut.mirror = true;
        let mirrored = target(&cut, (10.0, 5.0, 4.0), (50.0, 50.0, 50.0), &marks);

        assert!((plain[3] - 0.1).abs() < 1e-6 && (mirrored[3] + 0.1).abs() < 1e-6);
        assert!((plain[2] - 4.0).abs() < 1e-6 && (mirrored[2] + 4.0).abs() < 1e-6);
        // The eye at x = 60 becomes the left one in the mirror image.
        assert!((mirrored[6] + 0.3).abs() < 1e-6);
        assert!(plain[6] < plain[8] && mirrored[6] < mirrored[8]);
    }
}
