//! Training of a single cascade stage.

use facecascade::{Cascade, Feature, FixedCascade, FixedWeak, Weak};

use super::{Args, Faces, Negatives};
use crate::boost::{self, Side};
use crate::patch::WINDOW;
use crate::samples::{LAYOUT, Samples, TABLE_LEN};

/// Fewest weak learners a stage adds before it may stop.
const MIN_WEAK: usize = 2;

/// Summary of a trained stage.
pub struct Report {
    /// Number of weak learners the stage added.
    pub added: usize,
    /// Fraction of the stage's negatives that still pass its threshold.
    pub pass_rate: f64,
}

/// Boosts weak learners onto `cascade` until the stage rejects enough of `negatives`.
///
/// The stage threshold keeps `args.stage_hit` of the remaining faces, training and
/// held-out counted together; the faces below it are dropped from both sets.
pub fn train(
    args: &Args,
    features: &[Feature],
    faces: &mut Faces,
    held_out: &mut Faces,
    negatives: &Negatives,
    cascade: &mut Cascade,
) -> Report {
    let candidates = boost::candidates(features, [&faces.samples, &negatives.samples]);
    let negative_scores = negatives
        .samples
        .scores(cascade, &negatives.initial)
        .iter()
        .zip(&negatives.initial)
        .map(|(score, &initial)| score.unwrap_or(initial))
        .collect();
    let mut positive_side = Side::new(
        boost::bin_cache(&candidates, &faces.samples),
        faces.scores.clone(),
        1.0,
    );
    let mut negative_side = Side::new(
        boost::bin_cache(&candidates, &negatives.samples),
        negative_scores,
        -1.0,
    );
    let mut report = Report {
        added: 0,
        pass_rate: 1.0,
    };
    let mut threshold = f32::NEG_INFINITY;

    while report.added < args.max_weak {
        let weak = boost::round(&candidates, &mut positive_side, &mut negative_side);
        vote(&weak, &held_out.samples, &mut held_out.scores);
        cascade.weaks.push(weak);
        report.added += 1;

        threshold = hit_threshold(&[&positive_side.scores, &held_out.scores], args.stage_hit);
        report.pass_rate = pass_rate(&negative_side.scores, threshold);

        if args.verbose && report.added.is_multiple_of(5) {
            print_progress(
                report.added,
                &[&positive_side.scores, &held_out.scores],
                &negative_side.scores,
            );
        }

        if report.added >= MIN_WEAK && report.pass_rate <= args.stage_fpr {
            break;
        }
    }

    cascade
        .weaks
        .last_mut()
        .expect("a stage adds at least one learner")
        .reject = threshold;
    faces.scores = positive_side.scores;
    faces.drop_below(threshold);
    held_out.drop_below(threshold);

    report
}

/// Prints which fraction of the negatives would pass at several face hit rates.
fn print_progress(added: usize, face_scores: &[&[f32]], negative_scores: &[f32]) {
    let rates: Vec<String> = [0.999, 0.995, 0.99, 0.98, 0.95]
        .iter()
        .map(|&hit| {
            format!(
                "{:.3}",
                pass_rate(negative_scores, hit_threshold(face_scores, hit))
            )
        })
        .collect();

    println!(
        "  {added} weak learners: negatives passing at hit 0.999/0.995/0.99/0.98/0.95: {}",
        rates.join(" ")
    );
}

/// Adds the vote of `weak` to the running score of every sample, binned as the detector bins.
fn vote(weak: &Weak, samples: &Samples, scores: &mut [f32]) {
    let fixed = FixedCascade::new(&[FixedWeak::new(weak)], LAYOUT, WINDOW as u8, false);

    for (index, score) in scores.iter_mut().enumerate() {
        let bin = fixed.bin(0, samples.tables(), index * TABLE_LEN, samples.norm(index));
        *score += weak.lut[bin];
    }
}

/// The score threshold that keeps the fraction `hit` of all given face scores.
fn hit_threshold(score_sets: &[&[f32]], hit: f64) -> f32 {
    let mut scores: Vec<f32> = score_sets
        .iter()
        .flat_map(|set| set.iter().copied())
        .collect();
    scores.sort_by(f32::total_cmp);

    let dropped = ((1.0 - hit) * scores.len() as f64) as usize;

    scores.get(dropped).copied().unwrap_or(f32::NEG_INFINITY)
}

/// Fraction of scores at or above `threshold`.
fn pass_rate(scores: &[f32], threshold: f32) -> f64 {
    let passing = scores.iter().filter(|&&s| s >= threshold).count();

    passing as f64 / scores.len().max(1) as f64
}
