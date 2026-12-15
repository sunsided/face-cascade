//! The `prepare-eyes` subcommand: training data for the eye locator.
//!
//! The eye locator is an ordinary cascade whose "faces" are eyes. Its patches
//! are centered on an eye and as wide as the eye-to-mouth distance, so an eye
//! with its brow fills the window. Eyes on the right of the image are mirrored,
//! which makes all patches look like the eye on the left of the image; at run
//! time the mirrored cascade finds the other one.

use std::path::PathBuf;

use facecascade::GrayImage;
use rayon::prelude::*;

use crate::dataset::{Dataset, FRONTAL, Scene};
use crate::patch::{Cut, Mips, WINDOW};
use crate::prepare::{load_gray, shrink_scene, usable};
use crate::wider::{Face, Labels, join_quality, read_labels};

/// Faces turned further than this pose proxy show only one eye and are not used for patches.
const MAX_TURN: f32 = 0.33;

/// Side of the face surroundings stored for negative mining, in eye-to-mouth distances.
const CONTEXT: f32 = 4.6;

/// Arguments of the `prepare-eyes` subcommand.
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
    /// Directory to write `train.fcd` and `val.fcd` to.
    #[arg(long, default_value = "data-eyes")]
    out: PathBuf,
    /// Faces with a shorter box side are skipped; eyes of small faces are too blurry to learn from.
    #[arg(long, default_value_t = 64.0)]
    min_face: f32,
    /// Every n-th image goes to the validation split.
    #[arg(long, default_value_t = 10)]
    val_every: usize,
    /// Every n-th image also contributes its whole picture as a negative scene.
    #[arg(long, default_value_t = 6)]
    background_every: usize,
}

/// Implements the `prepare-eyes` subcommand.
///
/// # Errors
///
/// Fails if the labels or the output files cannot be read or written. Images that
/// fail to decode are skipped with a warning.
pub fn run(args: &Args) -> anyhow::Result<()> {
    let mut labels = read_labels(&args.labels)?;

    if let Some(attributes) = &args.attributes {
        join_quality(&mut labels, attributes)?;
    }

    std::fs::create_dir_all(&args.out)?;

    let harvests: Vec<(bool, Dataset)> = labels
        .par_iter()
        .enumerate()
        .filter_map(|(index, image)| {
            let validation = index % args.val_every == 0;
            harvest(args, image, index).map(|data| (validation, data))
        })
        .collect();

    for (validation, name) in [(false, "train.fcd"), (true, "val.fcd")] {
        let mut split = Dataset::default();

        for (_, data) in harvests.iter().filter(|h| h.0 == validation) {
            split.positives[FRONTAL].extend_from_slice(&data.positives[FRONTAL]);
            split.scenes.extend(data.scenes.iter().cloned());
        }

        println!(
            "{name}: {} eye patches, {} scenes",
            split.count(FRONTAL),
            split.scenes.len()
        );
        split.save(&args.out.join(name))?;
    }

    Ok(())
}

/// Cuts the eye patches and negative scenes of one image.
fn harvest(args: &Args, labels: &Labels, index: usize) -> Option<Dataset> {
    let gray = match load_gray(&args.images.join(&labels.path)) {
        Ok(gray) => gray,
        Err(error) => {
            eprintln!("skipping {}: {error}", labels.path);
            return None;
        }
    };
    let mips = Mips::new(gray);
    let mut rng = fastrand::Rng::with_seed(index as u64);
    let mut data = Dataset::default();

    for face in labels
        .faces
        .iter()
        .filter(|face| usable(face, args.min_face))
    {
        let Some((marks, reach)) = face.landmarks.zip(face.eye_mouth_distance()) else {
            continue;
        };

        if face.turn().is_some_and(|turn| turn.abs() < MAX_TURN) {
            cut_eyes(
                &mips,
                [marks[0], marks[1]],
                reach,
                &mut rng,
                &mut data.positives[FRONTAL],
            );
        }

        data.scenes
            .push(face_scene(mips.base(), face, [marks[0], marks[1]], reach));
    }

    if index.is_multiple_of(args.background_every) {
        data.scenes.push(shrink_scene(mips.base(), labels, 512));
    }

    Some(data)
}

/// Cuts one exact and one jittered patch per eye; the eye on the right of the image is mirrored.
fn cut_eyes(
    mips: &Mips,
    eyes: [[f32; 2]; 2],
    reach: f32,
    rng: &mut fastrand::Rng,
    out: &mut Vec<u8>,
) {
    let on_left = eyes[0][0] <= eyes[1][0];

    for (index, eye) in eyes.iter().enumerate() {
        for copy in 0..2 {
            let jitter = |rng: &mut fastrand::Rng, amount: f32| {
                if copy == 0 {
                    0.0
                } else {
                    (rng.f32() * 2.0 - 1.0) * amount
                }
            };
            let cut = Cut {
                cx: eye[0] + jitter(rng, 0.07) * reach,
                cy: eye[1] + jitter(rng, 0.07) * reach,
                side: reach * (1.0 + jitter(rng, 0.1)),
                angle: jitter(rng, 0.15),
                mirror: (index == 0) != on_left,
            };
            mips.cut(&cut, out);
        }
    }
}

/// The surroundings of a face, scaled so that an eye patch is window-sized, with both eyes marked.
///
/// The marked eye boxes keep the miner from collecting eyes as negatives.
fn face_scene(image: &GrayImage, face: &Face, eyes: [[f32; 2]; 2], reach: f32) -> Scene {
    let (cx, cy, _) = face.square();
    let half = CONTEXT * reach / 2.0;
    let left = (cx - half).max(0.0) as usize;
    let top = (cy - half).max(0.0) as usize;
    let crop = image.crop(left, top, (2.0 * half) as usize, (2.0 * half) as usize);
    let factor = WINDOW as f32 / reach;
    let width = ((crop.width() as f32 * factor) as usize).max(WINDOW);
    let height = ((crop.height() as f32 * factor) as usize).max(WINDOW);
    let scaled = crop.shrunk(width, height);
    let window = WINDOW as f32;

    Scene {
        width: width as u32,
        height: height as u32,
        pixels: scaled.data().to_vec(),
        faces: eyes
            .iter()
            .map(|eye| {
                let x = (eye[0] - left as f32) * factor;
                let y = (eye[1] - top as f32) * factor;

                [x - window / 2.0, y - window / 2.0, window, window]
            })
            .collect(),
    }
}
