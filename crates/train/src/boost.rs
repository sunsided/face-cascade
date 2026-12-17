//! Real `AdaBoost` with look-up-table weak learners over binned Haar features.
//!
//! Every candidate feature is binned once per stage for every sample. A boosting
//! round then only accumulates weights per bin, which is a tight loop over bytes.

use facecascade::{BINS, CompiledFeature, Feature, FixedCascade, FixedWeak, Weak, on_score_grid};
use rayon::prelude::*;

use crate::patch::WINDOW;
use crate::samples::{LAYOUT, Samples, TABLE_LEN};

/// Weight mass added to every bin so that empty bins get a finite vote.
const SMOOTHING: f64 = 1e-3;

/// Number of samples used to estimate the value range of a feature.
const RANGE_SAMPLES: usize = 1500;

/// A candidate weak learner: a feature and the binning of its value range.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// The feature.
    pub feature: Feature,
    /// The candidate as a one-learner integer cascade for sample tables, which bins
    /// samples exactly as the detector will.
    fixed: FixedCascade,
    /// Feature value at the lower edge of bin zero.
    lo: f32,
    /// Bins per unit of feature value.
    inv_step: f32,
}

impl Candidate {
    /// Bin of this candidate's feature value on sample `index`.
    fn bin(&self, samples: &Samples, index: usize) -> u8 {
        let bin = self
            .fixed
            .bin(0, samples.tables(), index * TABLE_LEN, samples.norm(index));

        // Bins are below BINS, so they fit a byte.
        bin as u8
    }

    /// Turns the candidate into a weak learner with the given vote table.
    fn weak(&self, lut: [f32; BINS]) -> Weak {
        Weak {
            feature: self.feature,
            lo: self.lo,
            inv_step: self.inv_step,
            lut,
            reject: f32::NEG_INFINITY,
        }
    }
}

/// Fits the bin range of each feature to the values seen on a subset of the samples.
///
/// The range spans the 2nd to 98th percentile, so a few outliers cannot squeeze
/// all other samples into the middle bins.
#[must_use]
pub fn candidates(features: &[Feature], sets: [&Samples; 2]) -> Vec<Candidate> {
    features
        .par_iter()
        .map(|feature| {
            let compiled = CompiledFeature::new(feature, LAYOUT);
            let mut values = Vec::with_capacity(RANGE_SAMPLES);

            for set in sets {
                let skip = (2 * set.len() / RANGE_SAMPLES).max(1);
                values.extend(
                    (0..set.len())
                        .step_by(skip)
                        .map(|i| compiled.value(set.tables(), i * TABLE_LEN, set.inv_sigma(i))),
                );
            }

            values.sort_by(f32::total_cmp);
            let lo = values[values.len() / 50];
            let hi = values[values.len() - 1 - values.len() / 50];

            let inv_step = BINS as f32 / (hi - lo).max(1e-3);
            let weak = Weak {
                feature: *feature,
                lo,
                inv_step,
                lut: [0.0; BINS],
                reject: f32::NEG_INFINITY,
            };

            Candidate {
                feature: *feature,
                fixed: FixedCascade::new(&[FixedWeak::new(&weak)], LAYOUT, WINDOW as u8, false),
                lo,
                inv_step,
            }
        })
        .collect()
}

/// Bins of all candidates on all samples, one row of `candidates.len()` bytes per sample.
#[must_use]
pub fn bin_cache(candidates: &[Candidate], samples: &Samples) -> Vec<u8> {
    let mut cache = vec![0u8; candidates.len() * samples.len()];

    if candidates.is_empty() {
        return cache;
    }

    cache
        .par_chunks_mut(candidates.len())
        .enumerate()
        .for_each(|(index, row)| {
            for (bin, candidate) in row.iter_mut().zip(candidates) {
                *bin = candidate.bin(samples, index);
            }
        });

    cache
}

/// One class of samples during a boosting stage.
pub struct Side {
    /// Bin rows from [`bin_cache`].
    pub cache: Vec<u8>,
    /// Current boosting weight per sample.
    pub weights: Vec<f64>,
    /// Running cascade score per sample.
    pub scores: Vec<f32>,
    /// Label sign: `+1.0` for faces, `-1.0` for non-faces.
    pub sign: f32,
}

impl Side {
    /// Starts a stage: weights follow the scores so far and sum to one half.
    #[must_use]
    pub fn new(cache: Vec<u8>, scores: Vec<f32>, sign: f32) -> Self {
        // Subtracting the best exponent keeps exp() in range; the constant cancels below.
        let exponents: Vec<f64> = scores.iter().map(|&s| f64::from(-sign * s)).collect();
        let top = exponents.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut weights: Vec<f64> = exponents.iter().map(|e| (e - top).exp()).collect();
        let total: f64 = weights.iter().sum();

        for weight in &mut weights {
            *weight *= 0.5 / total;
        }

        Self {
            cache,
            weights,
            scores,
            sign,
        }
    }

    /// Weight mass per candidate and bin, `candidates * BINS` entries.
    fn histograms(&self, candidates: usize) -> Vec<f64> {
        let empty = || vec![0.0f64; candidates * BINS];

        self.cache
            .par_chunks(candidates)
            .zip(&self.weights)
            .fold(empty, |mut histogram, (row, &weight)| {
                for (candidate, &bin) in row.iter().enumerate() {
                    histogram[candidate * BINS + usize::from(bin)] += weight;
                }

                histogram
            })
            .reduce(empty, |mut a, b| {
                a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                a
            })
    }

    /// Applies the votes of candidate `chosen` to scores and weights.
    fn apply(&mut self, candidates: usize, chosen: usize, lut: &[f32; BINS]) {
        for (index, row) in self.cache.chunks_exact(candidates).enumerate() {
            let vote = lut[usize::from(row[chosen])];
            self.scores[index] += vote;
            self.weights[index] *= f64::from(-self.sign * vote).exp();
        }
    }
}

/// Runs one boosting round and returns the weak learner it adds.
///
/// Picks the candidate with the smallest Schapire-Singer bound
/// `Z = 2 * sum_bins sqrt(W+ * W-)`, sets its votes to `ln(W+ / W-) / 2` and
/// updates the scores and weights of both sides.
pub fn round(candidates: &[Candidate], positives: &mut Side, negatives: &mut Side) -> Weak {
    let count = candidates.len();
    let faces = positives.histograms(count);
    let others = negatives.histograms(count);
    let bound = |c: usize| -> f64 {
        (0..BINS)
            .map(|b| (faces[c * BINS + b] * others[c * BINS + b]).sqrt())
            .sum()
    };

    let chosen = (0..count)
        .min_by(|&a, &b| bound(a).total_cmp(&bound(b)))
        .expect("at least one candidate");
    let lut: [f32; BINS] = core::array::from_fn(|b| {
        let face = faces[chosen * BINS + b] + SMOOTHING;
        let other = others[chosen * BINS + b] + SMOOTHING;

        // On the detector's score grid, so that training sums what the detector sums.
        on_score_grid((0.5 * (face / other).ln()) as f32)
    });

    positives.apply(count, chosen, &lut);
    negatives.apply(count, chosen, &lut);
    normalize(positives, negatives);

    candidates[chosen].weak(lut)
}

/// Rescales the weights of both sides so that together they sum to one.
fn normalize(positives: &mut Side, negatives: &mut Side) {
    let total: f64 = positives.weights.iter().chain(&negatives.weights).sum();

    for weight in positives.weights.iter_mut().chain(&mut negatives.weights) {
        *weight /= total;
    }
}
