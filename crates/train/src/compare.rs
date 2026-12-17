//! The `compare` subcommand: the integer scan path against the float reference, window by window.
//!
//! Every window of a plain image pyramid runs through the root and all branches
//! twice: with [`CompiledCascade`] in `f32` and with [`FixedCascade`] in integers.
//! The report counts how often the two disagree on accepting a window, how far the
//! scores of windows both accept lie apart, and the highest running score a live
//! window reaches, which bounds the score range a narrower integer type must hold.

use std::path::PathBuf;

use facecascade::{
    Cascade, CompiledCascade, FixedCascade, GrayImage, Integral, Layout, Model, SCORE_ONE,
};
use rayon::prelude::*;

use crate::cli::load_model;
use crate::dataset::Dataset;

/// Windows whose deviation is below this many gray levels count as flat.
const FLAT_SIGMA: f32 = 3.0;

/// Arguments of the `compare` subcommand.
#[derive(Debug, clap::Args)]
pub struct Args {
    /// Model file to compare on.
    #[arg(long, default_value = "models/default.fcm")]
    model: PathBuf,
    /// The `val.fcd` written by `prepare`.
    #[arg(long, default_value = "data/val.fcd")]
    data: PathBuf,
    /// The WIDER `images` directory.
    #[arg(long)]
    images: PathBuf,
    /// Compare on at most this many images.
    #[arg(long, default_value_t = 200)]
    limit: usize,
    /// Smallest window side in source pixels.
    #[arg(long, default_value_t = 48.0)]
    min_size: f32,
}

/// Agreement of the two paths on one kind of cascade run.
#[derive(Debug, Clone, Copy, Default)]
struct Agreement {
    /// Runs compared.
    runs: u64,
    /// Runs both paths accept.
    both: u64,
    /// Runs only the float path accepts.
    float_only: u64,
    /// Runs only the integer path accepts.
    fixed_only: u64,
    /// Disagreements on flat windows (deviation below [`FLAT_SIGMA`]).
    flat: u64,
}

impl Agreement {
    /// Counts one run.
    fn count(&mut self, by_float: bool, by_fixed: bool, low_contrast: bool) {
        self.runs += 1;
        self.both += u64::from(by_float && by_fixed);
        self.float_only += u64::from(by_float && !by_fixed);
        self.fixed_only += u64::from(by_fixed && !by_float);
        self.flat += u64::from(by_float != by_fixed && low_contrast);
    }

    /// Adds the counts of `other`.
    fn merge(&mut self, other: &Self) {
        self.runs += other.runs;
        self.both += other.both;
        self.float_only += other.float_only;
        self.fixed_only += other.fixed_only;
        self.flat += other.flat;
    }

    /// One report line.
    fn line(&self, name: &str) -> String {
        let accepted = (self.both + self.float_only).max(1) as f64;
        let disagreements = self.float_only + self.fixed_only;

        format!(
            "{name:<7} {} runs, {} accepted by both, {} float only, {} integer only \
             ({:.4}% of float accepts), {} of the disagreements flat",
            self.runs,
            self.both,
            self.float_only,
            self.fixed_only,
            100.0 * disagreements as f64 / accepted,
            self.flat,
        )
    }
}

/// Everything the comparison counts.
#[derive(Debug, Clone, Default)]
struct Tally {
    /// Windows scanned.
    windows: u64,
    /// Agreement on the root cascade.
    root: Agreement,
    /// Agreement on the branches, for windows both paths pass through the root.
    branches: Agreement,
    /// Absolute score differences of branch runs both paths accept.
    deltas: Vec<f32>,
    /// Highest running score of a window still alive, in units of [`SCORE_ONE`].
    peak: i32,
}

impl Tally {
    /// Adds everything `other` counted.
    fn merge(mut self, other: Self) -> Self {
        self.windows += other.windows;
        self.root.merge(&other.root);
        self.branches.merge(&other.branches);
        self.deltas.extend(other.deltas);
        self.peak = self.peak.max(other.peak);

        self
    }
}

/// One cascade in both forms plus its integer rejection thresholds.
struct Pair {
    /// The float reference.
    float: CompiledCascade,
    /// The integer path.
    fixed: FixedCascade,
    /// Rejection threshold per learner in units of [`SCORE_ONE`], as the integer path rounds it.
    rejects: Vec<i32>,
}

impl Pair {
    /// Compiles `cascade` both ways for `layout`.
    fn new(cascade: &Cascade, layout: Layout, window: u8, mirror: bool) -> Self {
        Self {
            float: CompiledCascade::new(cascade, layout, window, mirror),
            fixed: FixedCascade::from_cascade(cascade, layout, window, mirror),
            rejects: cascade
                .weaks
                .iter()
                .map(|w| (w.reject * SCORE_ONE as f32).floor() as i32)
                .collect(),
        }
    }

    /// Integer final score (or `None` on rejection) and the highest running score while alive.
    fn fixed_run(
        &self,
        sums: &[u32],
        origin: usize,
        norm: i32,
        initial: i32,
        trace: &mut Vec<i32>,
    ) -> (Option<i32>, i32) {
        self.fixed.trace(sums, origin, norm, initial, trace);
        let mut peak = initial;

        for (&score, &reject) in trace.iter().zip(&self.rejects) {
            if score < reject {
                return (None, peak);
            }

            peak = peak.max(score);
        }

        (Some(trace.last().copied().unwrap_or(initial)), peak)
    }
}

/// Implements the `compare` subcommand.
///
/// # Errors
///
/// Fails if the model, the data set or an image cannot be read.
pub fn run(args: &Args) -> anyhow::Result<()> {
    let model = load_model(&args.model)?;
    let data = Dataset::load(&args.data)?;
    let paths: Vec<&String> = data.eval.iter().take(args.limit).map(|i| &i.path).collect();

    let tally = paths
        .par_iter()
        .map(|path| compare_image(args, &model, path))
        .try_reduce(Tally::default, |a, b| Ok(a.merge(b)))?;

    report(&tally, paths.len());

    Ok(())
}

/// Compares both paths on every window of one image's pyramid.
fn compare_image(args: &Args, model: &Model, path: &str) -> anyhow::Result<Tally> {
    let picture = image::open(args.images.join(path))?.to_luma8();
    let gray = GrayImage::new(
        picture.width() as usize,
        picture.height() as usize,
        picture.into_raw(),
    )?;
    let window = usize::from(model.window);
    let mut tally = Tally::default();
    let mut scale = args.min_size / window as f32;
    let mut level = GrayImage::default();

    loop {
        let width = (gray.width() as f32 / scale) as usize;
        let height = (gray.height() as f32 / scale) as usize;

        if width.min(height) < window {
            break;
        }

        gray.resize_into(width, height, &mut level);
        compare_level(model, &Integral::new(&level), &mut tally);
        scale *= 1.25;
    }

    Ok(tally)
}

/// Compares both paths on every window of one pyramid level, with a step of two pixels.
fn compare_level(model: &Model, integral: &Integral, tally: &mut Tally) {
    let (layout, window) = (integral.layout(), model.window);
    let side = usize::from(window);
    let root = Pair::new(&model.root, layout, window, false);
    let branches: Vec<Pair> = model
        .branches
        .iter()
        .flat_map(|b| {
            let mirrored = b
                .mirror
                .then(|| Pair::new(&b.cascade, layout, window, true));
            core::iter::once(Pair::new(&b.cascade, layout, window, false)).chain(mirrored)
        })
        .collect();
    let sums = integral.sums();
    let mut trace = Vec::new();

    for y in (0..=integral.height() - side).step_by(2) {
        for x in (0..=integral.width() - side).step_by(2) {
            let origin = integral.origin(x, y);
            let inv_sigma = integral.inv_sigma(origin, side);
            let norm = integral.norm(origin, side);
            let low_contrast = inv_sigma > 1.0 / FLAT_SIGMA;
            let root_float = root.float.score(sums, origin, inv_sigma, 0.0);
            let (root_fixed, peak) = root.fixed_run(sums, origin, norm, 0, &mut trace);
            tally.windows += 1;
            tally.peak = tally.peak.max(peak);
            tally
                .root
                .count(root_float.is_some(), root_fixed.is_some(), low_contrast);

            let (Some(float), Some(fixed)) = (root_float, root_fixed) else {
                continue;
            };

            for pair in &branches {
                let branch_float = pair.float.score(sums, origin, inv_sigma, float);
                let (branch_fixed, peak) = pair.fixed_run(sums, origin, norm, fixed, &mut trace);
                tally.peak = tally.peak.max(peak);
                tally
                    .branches
                    .count(branch_float.is_some(), branch_fixed.is_some(), low_contrast);

                if let (Some(a), Some(b)) = (branch_float, branch_fixed) {
                    tally.deltas.push((a - b as f32 / SCORE_ONE as f32).abs());
                }
            }
        }
    }
}

/// Prints the comparison.
fn report(tally: &Tally, images: usize) {
    let mut deltas = tally.deltas.clone();
    deltas.sort_by(f32::total_cmp);
    let at = |q: f64| {
        deltas
            .get(((deltas.len() as f64 - 1.0) * q) as usize)
            .copied()
            .unwrap_or(0.0)
    };
    let mean = deltas.iter().sum::<f32>() / deltas.len().max(1) as f32;

    println!("{images} images, {} windows", tally.windows);
    println!("{}", tally.root.line("root"));
    println!("{}", tally.branches.line("branch"));
    println!(
        "score difference where both accept: mean {mean:.5}, p99 {:.5}, max {:.5}",
        at(0.99),
        at(1.0)
    );
    println!(
        "highest running score of a live window: {:.3} ({} units)",
        tally.peak as f32 / SCORE_ONE as f32,
        tally.peak
    );
}
