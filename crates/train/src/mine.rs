//! Hard-negative mining: collecting non-face windows the cascade still accepts.

use facecascade::{Cascade, CompiledCascade, GrayImage, Integral};
use rayon::prelude::*;

use crate::dataset::Scene;
use crate::patch::{PATCH_LEN, WINDOW};

/// Ratio between consecutive pyramid levels while mining.
const SCALE_FACTOR: f32 = 1.25;

/// Scenes scanned between checks of the quota.
const BATCH: usize = 128;

/// Limits of a mining run.
#[derive(Debug, Clone, Copy)]
pub struct Quota {
    /// Stop once this many windows were collected.
    pub windows: usize,
    /// Keep at most this many windows per scene, chosen at random among its hits.
    pub per_scene: usize,
    /// Seed for the scene order and the per-scene randomness.
    pub seed: u64,
}

/// Outcome of a mining run.
#[derive(Debug, Default)]
pub struct Mined {
    /// Flat buffer of collected [`PATCH_LEN`]-byte windows.
    pub patches: Vec<u8>,
    /// Number of windows that were evaluated.
    pub scanned: u64,
    /// Number of non-face windows that passed all cascades, before the per-scene cap.
    pub hits: u64,
}

impl Mined {
    /// Fraction of scanned non-face windows that passed, or zero before any scan.
    #[must_use]
    pub fn false_positive_rate(&self) -> f64 {
        if self.scanned == 0 {
            0.0
        } else {
            self.hits as f64 / self.scanned as f64
        }
    }

    /// Number of collected windows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.patches.len() / PATCH_LEN
    }

    /// Adds the result of one scene.
    fn absorb(&mut self, other: &Mined) {
        self.patches.extend_from_slice(&other.patches);
        self.scanned += other.scanned;
        self.hits += other.hits;
    }
}

/// Scans scenes in random order for non-face windows that pass every cascade in `cascades`.
///
/// Stops when the quota is filled or all scenes were scanned once. Each scene is
/// scanned over a pyramid with a random base scale and a random flip, so repeated
/// runs over the same scenes see different windows.
#[must_use]
pub fn mine(scenes: &[Scene], cascades: &[&Cascade], quota: &Quota) -> Mined {
    let mut order: Vec<usize> = (0..scenes.len()).collect();
    fastrand::Rng::with_seed(quota.seed).shuffle(&mut order);

    let mut total = Mined::default();

    for batch in order.chunks(BATCH) {
        let results: Vec<Mined> = batch
            .par_iter()
            .map(|&index| mine_scene(&scenes[index], cascades, quota, index as u64))
            .collect();

        for result in &results {
            total.absorb(result);
        }

        if total.len() >= quota.windows {
            break;
        }
    }

    total
}

/// Scans one scene at all pyramid levels.
fn mine_scene(scene: &Scene, cascades: &[&Cascade], quota: &Quota, index: u64) -> Mined {
    let mut rng = fastrand::Rng::with_seed(quota.seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut image = GrayImage::new(
        scene.width as usize,
        scene.height as usize,
        scene.pixels.clone(),
    )
    .expect("scene buffers match their dimensions");
    let flipped = rng.bool();

    if flipped {
        image = image.mirrored();
    }

    let mut mined = Mined::default();
    let mut reservoir = Reservoir::new(quota.per_scene);
    let mut scale = 1.0 + rng.f32() * (SCALE_FACTOR - 1.0);
    let mut level;

    loop {
        let width = (image.width() as f32 / scale) as usize;
        let height = (image.height() as f32 / scale) as usize;

        if width.min(height) < WINDOW {
            break;
        }

        level = image.shrunk(width, height);
        let view = LevelView {
            scene,
            scale,
            flipped,
        };
        scan_level(
            &level,
            cascades,
            &view,
            &mut mined,
            &mut reservoir,
            &mut rng,
        );
        scale *= SCALE_FACTOR;
    }

    mined.patches = reservoir.patches;

    mined
}

/// How a pyramid level maps back to its scene.
struct LevelView<'a> {
    /// The scene being scanned.
    scene: &'a Scene,
    /// Scene pixels per level pixel.
    scale: f32,
    /// Whether the level is a left-right flip of the scene.
    flipped: bool,
}

impl LevelView<'_> {
    /// Whether the window at level position `(x, y)` shows too much of an annotated face.
    ///
    /// A window is off limits when it shares more than 35 percent of the smaller of
    /// the two areas with a face box that is at least 0.4 windows in size. Much
    /// smaller faces inside a window are fine: at that scale the window is not a face.
    fn overlaps_face(&self, x: usize, y: usize) -> bool {
        let side = WINDOW as f32 * self.scale;
        let top = y as f32 * self.scale;
        let mut left = x as f32 * self.scale;

        if self.flipped {
            left = self.scene.width as f32 - left - side;
        }

        self.scene.faces.iter().any(|&[fx, fy, fw, fh]| {
            let overlap_x = (left + side).min(fx + fw) - left.max(fx);
            let overlap_y = (top + side).min(fy + fh) - top.max(fy);
            let shared = overlap_x.max(0.0) * overlap_y.max(0.0);

            fw.max(fh) >= 0.4 * side && shared > 0.35 * (side * side).min(fw * fh)
        })
    }
}

/// Uniform random selection of up to `capacity` patches from a stream of unknown length.
struct Reservoir {
    /// Flat buffer of the currently selected patches.
    patches: Vec<u8>,
    /// Maximum number of patches to keep.
    capacity: usize,
    /// Number of patches offered so far.
    seen: usize,
}

impl Reservoir {
    /// Creates an empty reservoir.
    fn new(capacity: usize) -> Self {
        Self {
            patches: Vec::with_capacity(capacity * PATCH_LEN),
            capacity,
            seen: 0,
        }
    }

    /// Decides whether the next offered patch is kept and where it goes.
    ///
    /// Returns the byte offset to write the patch to, growing the buffer if needed.
    fn slot(&mut self, rng: &mut fastrand::Rng) -> Option<usize> {
        self.seen += 1;

        if self.seen <= self.capacity {
            self.patches.resize(self.seen * PATCH_LEN, 0);
            return Some((self.seen - 1) * PATCH_LEN);
        }

        let pick = rng.usize(..self.seen);

        (pick < self.capacity).then_some(pick * PATCH_LEN)
    }
}

/// Slides the window over one level and offers every non-face hit to the reservoir.
fn scan_level(
    level: &GrayImage,
    cascades: &[&Cascade],
    view: &LevelView<'_>,
    mined: &mut Mined,
    reservoir: &mut Reservoir,
    rng: &mut fastrand::Rng,
) {
    let integral = Integral::new(level);
    let compiled: Vec<CompiledCascade> = cascades
        .iter()
        .map(|cascade| CompiledCascade::new(cascade, integral.layout(), WINDOW as u8, false))
        .collect();
    let sums = integral.sums();

    for y in 0..=level.height() - WINDOW {
        for x in 0..=level.width() - WINDOW {
            let origin = integral.origin(x, y);
            let inv_sigma = integral.inv_sigma(origin, WINDOW);
            mined.scanned += 1;

            // Each cascade starts from the score of the one before it, as in the detector.
            let passes = compiled
                .iter()
                .try_fold(0.0, |score, cascade| {
                    cascade.score(sums, origin, inv_sigma, score)
                })
                .is_some();

            if !passes || view.overlaps_face(x, y) {
                continue;
            }

            mined.hits += 1;

            if let Some(offset) = reservoir.slot(rng) {
                copy_window(
                    level,
                    x,
                    y,
                    &mut reservoir.patches[offset..offset + PATCH_LEN],
                );
            }
        }
    }
}

/// Copies the window at `(x, y)` into `out`.
fn copy_window(level: &GrayImage, x: usize, y: usize, out: &mut [u8]) {
    for (row, target) in out.as_chunks_mut::<WINDOW>().0.iter_mut().enumerate() {
        let start = (y + row) * level.width() + x;
        target.copy_from_slice(&level.data()[start..start + WINDOW]);
    }
}
