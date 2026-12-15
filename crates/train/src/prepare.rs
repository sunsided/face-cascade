//! The `prepare` subcommand: turns WIDER FACE into training and validation splits.

use std::path::{Path, PathBuf};

use facecascade::GrayImage;
use rayon::prelude::*;

use crate::dataset::{Dataset, EvalFace, EvalImage, FRONTAL, HALF, PROFILE, Scene};
use crate::patch::{Cut, Mips};
use crate::wider::{Face, Labels, Quality, join_quality, read_labels};

/// Largest in-plane rotation, in degrees, of faces used as positives.
const MAX_ROLL_DEG: f32 = 18.0;

/// Pose proxy below which a face counts as frontal (see [`Face::turn`]).
const FRONTAL_BELOW: f32 = 0.17;
/// Range of the pose proxy that counts as half profile. Overlaps both neighbors on purpose.
const HALF_RANGE: (f32, f32) = (0.13, 0.42);
/// Pose proxy from which a face counts as profile.
const PROFILE_FROM: f32 = 0.36;

/// Arguments of the `prepare` subcommand.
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
    #[arg(long, default_value = "data")]
    out: PathBuf,
    /// Faces with a shorter box side are not used as positives.
    #[arg(long, default_value_t = 36.0)]
    min_face: f32,
    /// Longer side of the stored negative images in pixels.
    #[arg(long, default_value_t = 512)]
    scene_side: usize,
    /// Every n-th image goes to the validation split.
    #[arg(long, default_value_t = 10)]
    val_every: usize,
    /// Jittered copies per frontal, half-profile and profile face.
    #[arg(long, num_args = 3, default_values_t = [2, 3, 5])]
    copies: Vec<usize>,
}

/// What one image contributes to a split.
#[derive(Default)]
struct Harvest {
    /// Patches per pose, see [`Dataset::positives`].
    positives: [Vec<u8>; 3],
    /// The shrunk image for negative mining.
    scene: Option<Scene>,
    /// The evaluation record of the image.
    eval: Option<EvalImage>,
}

/// Implements the `prepare` subcommand.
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
    println!("{} labeled images", labels.len());

    let harvests: Vec<(bool, Harvest)> = labels
        .par_iter()
        .enumerate()
        .filter_map(|(index, image)| {
            let validation = index % args.val_every == 0;
            harvest(args, image, validation, index as u64).map(|h| (validation, h))
        })
        .collect();

    for (validation, name) in [(false, "train.fcd"), (true, "val.fcd")] {
        let split = collect_split(harvests.iter().filter(|h| h.0 == validation).map(|h| &h.1));
        println!(
            "{name}: {} frontal, {} half, {} profile patches, {} scenes",
            split.count(FRONTAL),
            split.count(HALF),
            split.count(PROFILE),
            split.scenes.len()
        );
        split.save(&args.out.join(name))?;
    }

    Ok(())
}

/// Concatenates per-image harvests into one split.
fn collect_split<'a>(harvests: impl Iterator<Item = &'a Harvest>) -> Dataset {
    let mut split = Dataset::default();

    for harvest in harvests {
        for (all, new) in split.positives.iter_mut().zip(&harvest.positives) {
            all.extend_from_slice(new);
        }

        split.scenes.extend(harvest.scene.clone());
        split.eval.extend(harvest.eval.clone());
    }

    split
}

/// Decodes one image and cuts everything a split needs out of it.
fn harvest(args: &Args, labels: &Labels, validation: bool, seed: u64) -> Option<Harvest> {
    let gray = match load_gray(&args.images.join(&labels.path)) {
        Ok(gray) => gray,
        Err(error) => {
            eprintln!("skipping {}: {error}", labels.path);
            return None;
        }
    };
    let mips = Mips::new(gray);
    let mut rng = fastrand::Rng::with_seed(seed);
    let mut harvest = Harvest::default();

    for face in &labels.faces {
        cut_positives(
            args,
            &mips,
            face,
            validation,
            &mut rng,
            &mut harvest.positives,
        );
    }

    harvest.scene = Some(shrink_scene(mips.base(), labels, args.scene_side));
    harvest.eval = validation.then(|| eval_record(labels, args.min_face));

    Some(harvest)
}

/// Loads an image file as gray.
///
/// # Errors
///
/// Fails if the file cannot be read or decoded.
pub fn load_gray(path: &Path) -> anyhow::Result<GrayImage> {
    let picture = image::open(path)?.to_luma8();
    let (width, height) = (picture.width() as usize, picture.height() as usize);

    Ok(GrayImage::new(width, height, picture.into_raw())?)
}

/// Whether a face is large, upright and annotated well enough to serve as a positive.
pub fn usable(face: &Face, min_face: f32) -> bool {
    let large = face.bbox[2].max(face.bbox[3]) >= min_face;
    let upright = face
        .roll_deg()
        .is_some_and(|roll| roll.abs() <= MAX_ROLL_DEG);

    let good = face.quality.is_none_or(Quality::is_good);

    large && upright && good
}

/// Pose sets a face with the given pose proxy belongs to.
fn pose_sets(turn: f32) -> impl Iterator<Item = usize> {
    let turn = turn.abs();
    let member = [
        turn < FRONTAL_BELOW,
        (HALF_RANGE.0..HALF_RANGE.1).contains(&turn),
        turn >= PROFILE_FROM,
    ];

    (0..3).filter(move |&pose| member[pose])
}

/// Cuts the jittered patches of one face into the pose sets it belongs to.
fn cut_positives(
    args: &Args,
    mips: &Mips,
    face: &Face,
    validation: bool,
    rng: &mut fastrand::Rng,
    positives: &mut [Vec<u8>; 3],
) {
    let Some(turn) = face.turn().filter(|_| usable(face, args.min_face)) else {
        return;
    };
    let (cx, cy, side) = face.square();

    for pose in pose_sets(turn) {
        let copies = if validation { 1 } else { args.copies[pose] };

        for copy in 0..copies {
            // The first copy is exact; further copies are shifted, scaled and rotated a little.
            let jitter = |rng: &mut fastrand::Rng, amount: f32| {
                if copy == 0 {
                    0.0
                } else {
                    (rng.f32() * 2.0 - 1.0) * amount
                }
            };
            let cut = Cut {
                cx: cx + jitter(rng, 0.05) * side,
                cy: cy + jitter(rng, 0.05) * side,
                side: side * (1.0 + jitter(rng, 0.07)),
                angle: jitter(rng, 0.12),
                mirror: pose != FRONTAL && turn < 0.0,
            };
            mips.cut(&cut, &mut positives[pose]);
        }
    }
}

/// Shrinks an image so that its longer side is at most `side` and rescales the face boxes.
pub fn shrink_scene(image: &GrayImage, labels: &Labels, side: usize) -> Scene {
    let longer = image.width().max(image.height());
    let factor = (side as f32 / longer as f32).min(1.0);
    let width = ((image.width() as f32 * factor) as usize).max(1);
    let height = ((image.height() as f32 * factor) as usize).max(1);
    let small = image.shrunk(width, height);

    Scene {
        width: width as u32,
        height: height as u32,
        pixels: small.data().to_vec(),
        faces: labels
            .faces
            .iter()
            .map(|f| f.bbox.map(|v| v * factor))
            .collect(),
    }
}

/// Builds the evaluation record of a held-out image.
fn eval_record(labels: &Labels, min_face: f32) -> EvalImage {
    let faces = labels
        .faces
        .iter()
        .map(|face| {
            let (cx, cy, side) = face.square();

            EvalFace {
                square: [cx - side / 2.0, cy - side / 2.0, side],
                yaw_deg: face.yaw_deg(),
                required: usable(face, min_face),
            }
        })
        .collect();

    EvalImage {
        path: labels.path.clone(),
        faces,
    }
}
