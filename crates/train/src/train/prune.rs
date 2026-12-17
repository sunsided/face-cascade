//! Per-learner rejection thresholds for early exits (the "soft" in soft cascade).

use facecascade::{Cascade, FixedCascade, score_from_f32, score_to_f32};

use super::Faces;
use crate::patch::WINDOW;
use crate::samples::{LAYOUT, TABLE_LEN};

/// Gap between a rejection threshold and the lowest face score it must keep.
const MARGIN: f32 = 1e-3;

/// Running scores of all faces after every weak learner.
struct Traces {
    /// Number of weak learners, the length of one trace.
    width: usize,
    /// Concatenated traces, `width` scores per face.
    scores: Vec<f32>,
}

impl Traces {
    /// Evaluates `cascade` on every face of every set with the detector's integer path, ignoring rejection.
    fn new(cascade: &Cascade, sets: &[&mut Faces]) -> Self {
        let compiled = FixedCascade::from_cascade(cascade, LAYOUT, WINDOW as u8, false);
        let mut scores = Vec::new();
        let mut trace = Vec::new();

        for faces in sets {
            let samples = &faces.samples;

            for (index, &initial) in faces.initial.iter().enumerate().take(samples.len()) {
                let origin = index * TABLE_LEN;
                compiled.trace(
                    samples.tables(),
                    origin,
                    samples.norm(index),
                    score_from_f32(initial),
                    &mut trace,
                );
                scores.extend(trace.iter().map(|&units| score_to_f32(units)));
            }
        }

        Self {
            width: cascade.weaks.len(),
            scores,
        }
    }

    /// Running score of face `face` after weak learner `weak`.
    fn at(&self, face: usize, weak: usize) -> f32 {
        self.scores[face * self.width + weak]
    }
}

/// Sets every weak learner's rejection threshold and drops the faces that no longer pass.
///
/// Stage thresholds from training only act at stage ends, so a window would have
/// to run a whole stage before it can be rejected. Here every learner gets its own
/// threshold, just below the lowest running score among the faces still kept.
/// To keep single outliers from holding all thresholds down, a fraction `loss` of
/// the faces is given up along the way: learner by learner, the lowest-scoring
/// faces are dropped as long as the loss budget, which grows with the square root
/// of the learner's position, allows. Early learners see every window, so spending
/// the budget early buys the most speed.
pub fn prune(cascade: &mut Cascade, sets: &mut [&mut Faces], loss: f64) {
    let traces = Traces::new(cascade, sets);
    let total: usize = sets.iter().map(|faces| faces.samples.len()).sum();
    let budget = loss * total as f64;
    let mut alive: Vec<usize> = (0..total).collect();

    for (index, weak) in cascade.weaks.iter_mut().enumerate() {
        // Faces below an existing stage threshold are gone in any case.
        alive.retain(|&face| traces.at(face, index) >= weak.reject);

        let progress = (index + 1) as f64 / traces.width as f64;
        let allowed = (budget * progress.sqrt()) as usize;
        let spend = allowed
            .saturating_sub(total - alive.len())
            .min(alive.len().saturating_sub(1));

        alive.sort_by(|&a, &b| traces.at(a, index).total_cmp(&traces.at(b, index)));
        alive.drain(..spend);

        if let Some(&lowest) = alive.first() {
            weak.reject = weak.reject.max(traces.at(lowest, index) - MARGIN);
        }
    }

    retain_alive(sets, &alive, total);
}

/// Removes every face not listed in `alive` from its set.
fn retain_alive(sets: &mut [&mut Faces], alive: &[usize], total: usize) {
    let mut keep = vec![false; total];

    for &face in alive {
        keep[face] = true;
    }

    let mut offset = 0;

    for faces in sets.iter_mut() {
        let count = faces.samples.len();
        faces.retain(&keep[offset..offset + count]);
        offset += count;
    }
}
