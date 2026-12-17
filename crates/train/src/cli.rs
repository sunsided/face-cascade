//! Command-line interface of the trainer.

use std::path::PathBuf;

use anyhow::Context;
use clap::{Parser, Subcommand};
use facecascade::{Detector, GrayImage, Model, Params};

use crate::{compare, eval, eyes, pose, prepare, train};

/// Train, evaluate and try out `facecascade` models.
#[derive(Debug, Parser)]
#[command(version, about)]
pub struct Cli {
    /// The action to perform.
    #[command(subcommand)]
    command: Command,
}

/// The subcommands of `fc-train`.
#[derive(Debug, Subcommand)]
enum Command {
    /// Cut training patches and negative images out of WIDER FACE.
    Prepare(prepare::Args),
    /// Cut eye patches and their surroundings out of WIDER FACE, for the eye locator.
    PrepareEyes(eyes::Args),
    /// Train a model from prepared data.
    Train(train::Args),
    /// Train the head pose estimator directly from WIDER FACE.
    TrainPose(pose::Args),
    /// Measure recall and false positives on held-out images.
    Eval(eval::Args),
    /// Check the integer scan path against the float reference, window by window.
    Compare(compare::Args),
    /// Run a model on one image and write a copy with the detections drawn in.
    Detect(DetectArgs),
}

/// Arguments of the `detect` subcommand.
#[derive(Debug, clap::Args)]
struct DetectArgs {
    /// Model file to use.
    #[arg(long, default_value = "models/default.fcm")]
    model: PathBuf,
    /// Image to search for faces.
    image: PathBuf,
    /// Where to write the annotated image.
    #[arg(long, default_value = "detections.png")]
    out: PathBuf,
    /// Smallest face side in pixels.
    #[arg(long, default_value_t = 40.0)]
    min_size: f32,
    /// Minimum confidence of raw windows.
    #[arg(long, default_value_t = 0.5)]
    min_confidence: f32,
}

impl Cli {
    /// Runs the selected subcommand.
    ///
    /// # Errors
    ///
    /// Returns any I/O, decoding or data error of the subcommand.
    pub fn run(self) -> anyhow::Result<()> {
        match self.command {
            Command::Prepare(args) => prepare::run(&args),
            Command::PrepareEyes(args) => eyes::run(&args),
            Command::Train(args) => train::run(&args),
            Command::TrainPose(args) => pose::run(&args),
            Command::Eval(args) => eval::run(&args),
            Command::Compare(args) => compare::run(&args),
            Command::Detect(args) => detect(&args),
        }
    }
}

/// Loads a model file.
///
/// # Errors
///
/// Fails if the file cannot be read or is not a valid model.
pub fn load_model(path: &PathBuf) -> anyhow::Result<Model> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;

    Ok(Model::from_bytes(&bytes)?)
}

/// Implements the `detect` subcommand.
fn detect(args: &DetectArgs) -> anyhow::Result<()> {
    let mut detector = Detector::new(load_model(&args.model)?);
    let mut picture = image::open(&args.image)?.to_rgb8();
    let (width, height) = (picture.width() as usize, picture.height() as usize);
    let gray = GrayImage::from_rgb(width, height, picture.as_raw())?;
    let params = Params {
        min_size: args.min_size,
        min_confidence: args.min_confidence,
        ..Params::default()
    };

    let start = std::time::Instant::now();
    let faces = detector.detect(&gray, &params);
    let elapsed = start.elapsed();

    for face in &faces {
        println!(
            "{:?} yaw {:+.0} conf {:.2} score {:.1} n {} at ({:.0}, {:.0}) size {:.0}",
            face.view,
            face.yaw_deg,
            face.confidence,
            face.score,
            face.neighbors,
            face.x,
            face.y,
            face.size
        );
        draw_square(
            &mut picture,
            face.x,
            face.y,
            face.size,
            yaw_color(face.yaw_deg),
        );
    }

    println!("{} faces in {elapsed:.2?} ({width}x{height})", faces.len());
    picture.save(&args.out)?;

    Ok(())
}

/// Color that encodes yaw: green for frontal, toward red for right, toward blue for left.
fn yaw_color(yaw_deg: f32) -> [u8; 3] {
    let turn = (yaw_deg.abs() / 75.0).min(1.0);
    let side = (255.0 * turn) as u8;
    let front = (255.0 * (1.0 - turn)) as u8;

    if yaw_deg >= 0.0 {
        [side, front, 0]
    } else {
        [0, front, side]
    }
}

/// Draws a two-pixel square outline, clipped to the picture.
fn draw_square(picture: &mut image::RgbImage, x: f32, y: f32, size: f32, color: [u8; 3]) {
    let (left, top) = (x as i64, y as i64);
    let extent = size as i64;

    for offset in 0..extent {
        for thickness in 0..2 {
            let points = [
                (left + offset, top + thickness),
                (left + offset, top + extent - 1 - thickness),
                (left + thickness, top + offset),
                (left + extent - 1 - thickness, top + offset),
            ];

            for (px, py) in points {
                put_pixel(picture, px, py, color);
            }
        }
    }
}

/// Sets one pixel if it lies inside the picture.
fn put_pixel(picture: &mut image::RgbImage, x: i64, y: i64, color: [u8; 3]) {
    if x >= 0 && y >= 0 && x < i64::from(picture.width()) && y < i64::from(picture.height()) {
        picture.put_pixel(x as u32, y as u32, image::Rgb(color));
    }
}
