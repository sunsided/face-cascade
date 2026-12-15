//! Fitting the score-to-confidence mapping of a finished cascade.

use facecascade::{Calibration, Cascade};

use super::{Faces, Job, Negatives, chain};
use crate::mine::{Quota, mine};
use crate::samples::Samples;

/// Hard negatives to collect from the held-out scenes.
const NEGATIVES: usize = 4000;

/// Fewest scores per class for a meaningful fit.
const MIN_SCORES: usize = 50;

/// Newton iterations of the logistic fit; it converges in far fewer.
const ITERATIONS: usize = 50;

/// Fits a logistic curve separating held-out faces from held-out false positives.
///
/// Both classes get equal total weight, so a confidence of 0.5 marks the score at
/// which a surviving window is as likely a face as one of the detector's own
/// mistakes. Falls back to the training faces when too few held-out faces remain
/// and to the identity mapping when there are too few false positives to fit.
pub fn fit(
    job: &Job<'_>,
    cascade: &Cascade,
    held_out: &Faces,
    faces: &Faces,
    seed: u64,
) -> Calibration {
    let quota = Quota {
        windows: NEGATIVES,
        per_scene: 20,
        seed,
    };
    let mined = mine(job.val_scenes, &chain(&job.prefix, cascade), &quota);
    let hard = Negatives::new(&mined.patches, &job.prefix);
    let negatives = final_scores(&hard.samples, &hard.initial, cascade);
    let mut positives = final_scores(&held_out.samples, &held_out.initial, cascade);

    if positives.len() < MIN_SCORES {
        positives = final_scores(&faces.samples, &faces.initial, cascade);
    }

    println!(
        "[{}] held-out: false positive rate {:.2e}, {} faces and {} false positives for calibration",
        job.name,
        mined.false_positive_rate(),
        positives.len(),
        negatives.len()
    );

    if positives.len() < MIN_SCORES || negatives.len() < MIN_SCORES {
        return Calibration::default();
    }

    logistic(&positives, &negatives)
}

/// Final scores of the samples the cascade accepts.
fn final_scores(samples: &Samples, initial: &[f32], cascade: &Cascade) -> Vec<f32> {
    samples
        .scores(cascade, initial)
        .into_iter()
        .flatten()
        .collect()
}

/// Class-balanced logistic regression of label on score by Newton's method.
fn logistic(positives: &[f32], negatives: &[f32]) -> Calibration {
    let classes = [
        (positives, 1.0, 0.5 / positives.len() as f64),
        (negatives, 0.0, 0.5 / negatives.len() as f64),
    ];
    let (mut a, mut b) = (0.0f64, 0.0f64);

    for _ in 0..ITERATIONS {
        let (mut ga, mut gb, mut haa, mut hab, mut hbb) = (0.0, 0.0, 0.0, 0.0, 1e-9);

        for (scores, label, weight) in classes {
            for &score in scores {
                let s = f64::from(score);
                let p = 1.0 / (1.0 + (-(a * s + b)).exp());
                let curvature = weight * p * (1.0 - p);
                ga += weight * (p - label) * s;
                gb += weight * (p - label);
                haa += curvature * s * s;
                hab += curvature * s;
                hbb += curvature;
            }
        }

        let determinant = (haa + 1e-9) * hbb - hab * hab;

        if determinant.abs() < 1e-18 {
            break;
        }

        a -= (hbb * ga - hab * gb) / determinant;
        b -= ((haa + 1e-9) * gb - hab * ga) / determinant;
    }

    Calibration {
        a: a as f32,
        b: b as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scores of two overlapping classes are mapped to confidences on the right side of 0.5.
    #[test]
    fn separates_classes() {
        let positives: Vec<f32> = (0..200).map(|i| 4.0 + (i % 20) as f32 * 0.3).collect();
        let negatives: Vec<f32> = (0..200).map(|i| 1.0 + (i % 20) as f32 * 0.3).collect();
        let calibration = logistic(&positives, &negatives);

        assert!(calibration.a > 0.0);
        assert!(calibration.confidence(9.0) > 0.9);
        assert!(calibration.confidence(1.0) < 0.1);
    }
}
