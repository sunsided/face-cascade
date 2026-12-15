//! The `train` subcommand: boosts the root cascade and one branch per pose.
//!
//! ```mermaid
//! flowchart TD
//!   mine[mine negatives that pass the cascade so far] --> enough{enough, and false positive rate above target?}
//!   enough -- no --> calibrate[fit score to confidence]
//!   enough -- yes --> stage[boost weak learners until the stage rejects enough negatives]
//!   stage --> drop[set stage threshold, drop the few faces below it]
//!   drop --> prune[tighten per-learner rejection thresholds]
//!   prune --> mine
//! ```

mod calibrate;
mod prune;
mod stage;

use std::path::PathBuf;

use facecascade::{Branch, Cascade, Feature, Model, Pose};

use crate::dataset::{Dataset, FRONTAL, HALF, PROFILE, Scene};
use crate::features;
use crate::mine::{Quota, mine};
use crate::patch::{PATCH_LEN, WINDOW, mirror_patch};
use crate::samples::Samples;

/// Arguments of the `train` subcommand.
#[derive(Debug, clap::Args)]
pub struct Args {
    /// Directory with `train.fcd` and `val.fcd` from the `prepare` subcommand.
    #[arg(long, default_value = "data")]
    data: PathBuf,
    /// Where to write the model. It is rewritten after every finished cascade.
    #[arg(long, default_value = "models/default.fcm")]
    out: PathBuf,
    /// Random features offered to each stage.
    #[arg(long, default_value_t = 12_000)]
    pub pool: usize,
    /// Maximum number of face patches per cascade.
    #[arg(long, default_value_t = 24_000)]
    max_positives: usize,
    /// Negative windows mined per stage.
    #[arg(long, default_value_t = 12_000)]
    negatives: usize,
    /// A cascade ends when mining finds fewer negatives than this.
    #[arg(long, default_value_t = 1_500)]
    min_negatives: usize,
    /// Negative windows kept per scene and stage.
    #[arg(long, default_value_t = 6)]
    per_scene: usize,
    /// Fraction of non-face windows the root may pass on to the branches.
    #[arg(long, default_value_t = 0.03)]
    root_fpr: f64,
    /// Fraction of non-face windows a branch may accept, root included.
    #[arg(long, default_value_t = 1e-6)]
    target_fpr: f64,
    /// Maximum number of stages of the root cascade.
    #[arg(long, default_value_t = 4)]
    root_stages: usize,
    /// Maximum number of stages of a branch cascade.
    #[arg(long, default_value_t = 16)]
    max_stages: usize,
    /// Fraction of the remaining faces every stage must keep.
    #[arg(long, default_value_t = 0.997)]
    pub stage_hit: f64,
    /// Fraction of its negatives a stage may let through.
    #[arg(long, default_value_t = 0.35)]
    pub stage_fpr: f64,
    /// Maximum number of weak learners per stage.
    #[arg(long, default_value_t = 150)]
    pub max_weak: usize,
    /// Fraction of the remaining faces given up after each stage to tighten early rejection.
    #[arg(long, default_value_t = 0.003)]
    prune_loss: f64,
    /// Train one cascade without root or poses, on the first patch set only.
    ///
    /// This is how the eye locator is trained. The cascade is stored as a mirrored
    /// branch with a nominal yaw of one degree, so the sign of a detection's yaw
    /// tells which way round the pattern was found.
    #[arg(long)]
    single: bool,
    /// Print the progress of every stage while it is being boosted.
    #[arg(long)]
    pub verbose: bool,
    /// Seed for all random choices.
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

/// Everything needed to train one cascade.
struct Job<'a> {
    /// Name for the log.
    name: &'static str,
    /// Face patches to train on.
    positives: Vec<u8>,
    /// Held-out face patches for thresholds and calibration.
    validation: Vec<u8>,
    /// Scenes to mine training negatives from.
    scenes: &'a [Scene],
    /// Held-out scenes to mine calibration negatives from.
    val_scenes: &'a [Scene],
    /// Cascades a window has to pass before it reaches this one.
    prefix: Vec<&'a Cascade>,
    /// The cascade is done when its false positive rate, prefix included, is at most this.
    target_fpr: f64,
    /// Maximum number of stages.
    max_stages: usize,
}

/// Implements the `train` subcommand.
///
/// # Errors
///
/// Fails if the data cannot be loaded or the model cannot be written.
pub fn run(args: &Args) -> anyhow::Result<()> {
    let train = Dataset::load(&args.data.join("train.fcd"))?;
    let val = Dataset::load(&args.data.join("val.fcd"))?;
    let all_features = features::enumerate();
    let mut rng = fastrand::Rng::with_seed(args.seed);
    println!(
        "{} features, {} training scenes",
        all_features.len(),
        train.scenes.len()
    );

    if args.single {
        return run_single(args, &train, &val, &all_features, &mut rng);
    }

    let root_job = Job {
        name: "root",
        positives: all_poses(&train, args.max_positives, &mut rng),
        validation: all_poses(&val, usize::MAX, &mut rng),
        scenes: &train.scenes,
        val_scenes: &val.scenes,
        prefix: Vec::new(),
        target_fpr: args.root_fpr,
        max_stages: args.root_stages,
    };
    let mut model = Model {
        window: WINDOW as u8,
        root: train_cascade(&root_job, args, &all_features),
        branches: Vec::new(),
    };

    for (index, pose, yaw_deg) in [
        (FRONTAL, Pose::Frontal, 0.0),
        (HALF, Pose::Half, 40.0),
        (PROFILE, Pose::Profile, 72.0),
    ] {
        let symmetric = pose == Pose::Frontal;
        let job = Job {
            name: ["frontal", "half", "profile"][index],
            positives: pose_patches(
                &train.positives[index],
                symmetric,
                args.max_positives,
                &mut rng,
            ),
            validation: pose_patches(&val.positives[index], symmetric, usize::MAX, &mut rng),
            scenes: &train.scenes,
            val_scenes: &val.scenes,
            prefix: vec![&model.root],
            target_fpr: args.target_fpr,
            max_stages: args.max_stages,
        };
        let cascade = train_cascade(&job, args, &all_features);

        model.branches.push(Branch {
            pose,
            yaw_deg,
            mirror: !symmetric,
            cascade,
        });
        save(&model, &args.out)?;
    }

    Ok(())
}

/// Trains the single mirrored cascade of `--single` mode.
fn run_single(
    args: &Args,
    train: &Dataset,
    val: &Dataset,
    all_features: &[Feature],
    rng: &mut fastrand::Rng,
) -> anyhow::Result<()> {
    let job = Job {
        name: "single",
        positives: pose_patches(&train.positives[FRONTAL], false, args.max_positives, rng),
        validation: pose_patches(&val.positives[FRONTAL], false, usize::MAX, rng),
        scenes: &train.scenes,
        val_scenes: &val.scenes,
        prefix: Vec::new(),
        target_fpr: args.target_fpr,
        max_stages: args.max_stages,
    };
    let branch = Branch {
        pose: Pose::Frontal,
        yaw_deg: 1.0,
        mirror: true,
        cascade: train_cascade(&job, args, all_features),
    };
    let model = Model {
        window: WINDOW as u8,
        root: Cascade::default(),
        branches: vec![branch],
    };

    save(&model, &args.out)
}

/// Writes the model file, creating its directory if needed.
fn save(model: &Model, path: &PathBuf) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    std::fs::write(path, model.to_bytes())?;
    println!(
        "wrote {} ({} weak learners)",
        path.display(),
        model.weak_count()
    );

    Ok(())
}

/// Patches of one pose, optionally with their mirror images, capped at `limit` patches.
fn pose_patches(
    patches: &[u8],
    with_mirrors: bool,
    limit: usize,
    rng: &mut fastrand::Rng,
) -> Vec<u8> {
    let mut all = patches.to_vec();

    if with_mirrors {
        for patch in patches.as_chunks::<PATCH_LEN>().0 {
            mirror_patch(patch, &mut all);
        }
    }

    subsample(&all, limit, rng)
}

/// Patches of all poses facing both ways, capped at `limit` patches.
fn all_poses(data: &Dataset, limit: usize, rng: &mut fastrand::Rng) -> Vec<u8> {
    let mut all = Vec::new();

    for patches in &data.positives {
        all.extend_from_slice(patches);

        for patch in patches.as_chunks::<PATCH_LEN>().0 {
            mirror_patch(patch, &mut all);
        }
    }

    subsample(&all, limit, rng)
}

/// Picks at most `limit` patches at random.
fn subsample(patches: &[u8], limit: usize, rng: &mut fastrand::Rng) -> Vec<u8> {
    let count = patches.len() / PATCH_LEN;

    if count <= limit {
        return patches.to_vec();
    }

    let mut order: Vec<usize> = (0..count).collect();
    rng.shuffle(&mut order);
    order.truncate(limit);

    order
        .iter()
        .flat_map(|&i| patches[i * PATCH_LEN..(i + 1) * PATCH_LEN].iter().copied())
        .collect()
}

/// Face samples with their running cascade scores.
pub struct Faces {
    /// The samples still accepted by the cascade.
    pub samples: Samples,
    /// Score each sample enters the cascade with: the final score of the prefix cascades.
    pub initial: Vec<f32>,
    /// Running cascade score per sample.
    pub scores: Vec<f32>,
}

impl Faces {
    /// Builds the set from patches, dropping those the prefix cascades reject.
    fn new(patches: &[u8], prefix: &[&Cascade]) -> Self {
        let mut samples = Samples::from_patches(patches);
        let entry = samples.prefix_scores(prefix);
        let keep: Vec<bool> = entry.iter().map(Option::is_some).collect();
        let initial: Vec<f32> = entry.into_iter().flatten().collect();
        samples.retain(&keep);

        Self {
            samples,
            scores: initial.clone(),
            initial,
        }
    }

    /// Keeps only the samples whose flag in `keep` is set.
    pub fn retain(&mut self, keep: &[bool]) {
        let mut flags = keep.iter().cycle();

        self.samples.retain(keep);
        self.initial
            .retain(|_| *flags.next().expect("cycle never ends"));
        self.scores
            .retain(|_| *flags.next().expect("cycle never ends"));
    }

    /// Drops the samples scoring below `threshold`.
    pub fn drop_below(&mut self, threshold: f32) {
        let keep: Vec<bool> = self.scores.iter().map(|&s| s >= threshold).collect();

        self.retain(&keep);
    }
}

/// Trains one cascade stage by stage and finishes it with pruning and calibration.
fn train_cascade(job: &Job<'_>, args: &Args, all_features: &[Feature]) -> Cascade {
    let mut faces = Faces::new(&job.positives, &job.prefix);
    let mut held_out = Faces::new(&job.validation, &job.prefix);
    let mut cascade = Cascade::default();
    let mut rng = fastrand::Rng::with_seed(args.seed ^ job.name.len() as u64);
    println!(
        "[{}] {} faces, {} held out",
        job.name,
        faces.samples.len(),
        held_out.samples.len()
    );

    for stage in 0.. {
        let chain = chain(&job.prefix, &cascade);
        let quota = Quota {
            windows: args.negatives,
            per_scene: args.per_scene,
            seed: rng.u64(..),
        };
        let start = std::time::Instant::now();
        let mined = mine(job.scenes, &chain, &quota);
        let rate = mined.false_positive_rate();
        println!(
            "[{}] stage {stage}: false positive rate {rate:.2e} ({} hits in {:.1e} windows, {:.0?})",
            job.name,
            mined.hits,
            mined.scanned as f64,
            start.elapsed()
        );

        let done = stage > 0 && rate <= job.target_fpr;

        if done || stage == job.max_stages || mined.len() < args.min_negatives {
            break;
        }

        let negatives = Negatives::new(&mined.patches, &job.prefix);
        let features = features::sample(all_features, args.pool, &mut rng);
        let report = stage::train(
            args,
            &features,
            &mut faces,
            &mut held_out,
            &negatives,
            &mut cascade,
        );
        prune::prune(
            &mut cascade,
            &mut [&mut faces, &mut held_out],
            args.prune_loss,
        );
        println!(
            "[{}] stage {stage}: {} weak learners ({} total), passes {:.3} of its negatives, {} faces left",
            job.name,
            report.added,
            cascade.weaks.len(),
            report.pass_rate,
            faces.samples.len()
        );
    }

    cascade.calibration = calibrate::fit(job, &cascade, &held_out, &faces, rng.u64(..));
    println!(
        "[{}] done: {} weak learners, calibration {:?}",
        job.name,
        cascade.weaks.len(),
        cascade.calibration
    );

    cascade
}

/// Mined non-face samples with the score they enter the cascade with.
pub struct Negatives {
    /// The samples.
    pub samples: Samples,
    /// Final score of the prefix cascades per sample.
    pub initial: Vec<f32>,
}

impl Negatives {
    /// Builds the set from mined patches, all of which pass the prefix cascades.
    fn new(patches: &[u8], prefix: &[&Cascade]) -> Self {
        let samples = Samples::from_patches(patches);
        let initial = samples
            .prefix_scores(prefix)
            .into_iter()
            .map(|s| s.unwrap_or(0.0))
            .collect();

        Self { samples, initial }
    }
}

/// The prefix cascades followed by the cascade being trained.
fn chain<'a>(prefix: &[&'a Cascade], cascade: &'a Cascade) -> Vec<&'a Cascade> {
    prefix.iter().copied().chain([cascade]).collect()
}
