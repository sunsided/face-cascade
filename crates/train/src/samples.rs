//! Training samples stored as ready-to-evaluate integral tables.

use facecascade::{
    CHANNELS, Cascade, FixedCascade, GrayImage, Integral, Layout, score_from_f32, score_to_f32,
};

use crate::patch::{PATCH_LEN, WINDOW};

/// Entries per row of a sample's integral table.
pub const STRIDE: usize = WINDOW + 1;

/// Layout of the integral tables of one sample.
pub const LAYOUT: Layout = Layout {
    stride: STRIDE,
    plane: STRIDE * STRIDE,
};

/// Entries in the integral tables of one sample, all channels together.
pub const TABLE_LEN: usize = CHANNELS * LAYOUT.plane;

/// A set of window-sized samples with precomputed integral tables.
///
/// The tables of all samples sit back to back in one buffer, so the table of
/// sample `i` starts at index `i * TABLE_LEN` and features compiled for
/// [`LAYOUT`] evaluate on it exactly as they do inside the detector.
#[derive(Debug, Clone, Default)]
pub struct Samples {
    /// Concatenated integral tables, [`TABLE_LEN`] entries per sample.
    tables: Vec<u32>,
    /// Reciprocal standard deviation of each sample.
    inv_sigma: Vec<f32>,
    /// Integer normalization of each sample, see [`Integral::norm`].
    norm: Vec<i32>,
}

impl Samples {
    /// Builds samples from a flat buffer of [`PATCH_LEN`]-byte patches.
    #[must_use]
    pub fn from_patches(patches: &[u8]) -> Self {
        let mut samples = Self::default();

        for patch in patches.as_chunks::<PATCH_LEN>().0 {
            samples.push(patch);
        }

        samples
    }

    /// Appends one patch of [`PATCH_LEN`] pixels.
    ///
    /// # Panics
    ///
    /// Panics if `patch` has the wrong length.
    pub fn push(&mut self, patch: &[u8]) {
        let image =
            GrayImage::new(WINDOW, WINDOW, patch.to_vec()).expect("patch has PATCH_LEN pixels");
        let integral = Integral::new(&image);

        self.tables.extend_from_slice(integral.sums());
        self.inv_sigma.push(integral.inv_sigma(0, WINDOW));
        self.norm.push(integral.norm(0, WINDOW));
    }

    /// Number of samples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inv_sigma.len()
    }

    /// The concatenated integral tables.
    #[must_use]
    pub fn tables(&self) -> &[u32] {
        &self.tables
    }

    /// Reciprocal standard deviation of sample `index`.
    #[must_use]
    pub fn inv_sigma(&self, index: usize) -> f32 {
        self.inv_sigma[index]
    }

    /// Integer normalization of sample `index`, see [`Integral::norm`].
    #[must_use]
    pub fn norm(&self, index: usize) -> i32 {
        self.norm[index]
    }

    /// Scores every sample with `cascade`, starting from the sample's entry in `initial`.
    ///
    /// `None` marks rejected samples. Scores come from the integer path the
    /// detector runs, converted to float.
    ///
    /// # Panics
    ///
    /// Panics if `initial` does not have one entry per sample.
    #[must_use]
    pub fn scores(&self, cascade: &Cascade, initial: &[f32]) -> Vec<Option<f32>> {
        assert_eq!(initial.len(), self.len(), "one initial score per sample");

        let compiled = FixedCascade::from_cascade(cascade, LAYOUT, WINDOW as u8, false);

        (0..self.len())
            .map(|i| self.fixed_score(&compiled, i, initial[i]))
            .collect()
    }

    /// Final score of every sample after running the cascades in `prefix` one after another.
    ///
    /// Each cascade starts from the previous one's score; `None` marks samples
    /// that any of them rejects. With an empty prefix every sample scores zero.
    #[must_use]
    pub fn prefix_scores(&self, prefix: &[&Cascade]) -> Vec<Option<f32>> {
        let mut scores = vec![Some(0.0); self.len()];

        for cascade in prefix {
            let compiled = FixedCascade::from_cascade(cascade, LAYOUT, WINDOW as u8, false);

            for (index, score) in scores.iter_mut().enumerate() {
                *score = score.and_then(|initial| self.fixed_score(&compiled, index, initial));
            }
        }

        scores
    }

    /// Integer score of sample `index` under `compiled`, starting from `initial`, as a float.
    fn fixed_score(&self, compiled: &FixedCascade, index: usize, initial: f32) -> Option<f32> {
        compiled
            .score(
                &self.tables,
                index * TABLE_LEN,
                self.norm[index],
                score_from_f32(initial),
            )
            .map(score_to_f32)
    }

    /// Keeps only the samples whose flag in `keep` is set.
    ///
    /// # Panics
    ///
    /// Panics if `keep` does not have one flag per sample.
    pub fn retain(&mut self, keep: &[bool]) {
        assert_eq!(keep.len(), self.len(), "one flag per sample");

        let mut kept = Self::default();

        for (index, _) in keep.iter().enumerate().filter(|(_, keep)| **keep) {
            let start = index * TABLE_LEN;
            kept.tables
                .extend_from_slice(&self.tables[start..start + TABLE_LEN]);
            kept.inv_sigma.push(self.inv_sigma[index]);
            kept.norm.push(self.norm[index]);
        }

        *self = kept;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features;
    use facecascade::CompiledFeature;

    /// The trainer scores a patch exactly as the detector scores the same window.
    #[test]
    fn scores_match_detector() {
        use facecascade::{
            Branch, Calibration, Detector, Model, Params, Pose, Weak, on_score_grid,
        };

        let mut rng = fastrand::Rng::with_seed(11);
        let mut cascade = || Cascade {
            weaks: features::sample(&features::enumerate(), 40, &mut rng.clone())
                .into_iter()
                .map(|feature| Weak {
                    feature,
                    lo: -1.0 - rng.f32(),
                    inv_step: 1.0 + 20.0 * rng.f32(),
                    lut: core::array::from_fn(|_| on_score_grid(rng.f32() - 0.4)),
                    reject: f32::NEG_INFINITY,
                })
                .collect(),
            calibration: Calibration::default(),
        };
        let model = Model {
            window: WINDOW as u8,
            root: cascade(),
            branches: vec![Branch {
                pose: Pose::Frontal,
                yaw_deg: 0.0,
                mirror: false,
                cascade: cascade(),
            }],
        };
        let patch: Vec<u8> = (0..PATCH_LEN).map(|_| rng.u8(..)).collect();
        let samples = Samples::from_patches(&patch);
        let expected = samples.prefix_scores(&[&model.root, &model.branches[0].cascade])[0];
        let image = GrayImage::new(WINDOW, WINDOW, patch).unwrap();
        let params = Params {
            min_size: WINDOW as f32,
            min_confidence: 0.0,
            ..Params::default()
        };
        let found = Detector::new(model).candidates(&image, &params);

        assert_eq!(found.len(), 1);
        assert_eq!(Some(found[0].score), expected);
    }

    /// Compiled feature values on sample tables match a brute-force evaluation on the pixels.
    #[test]
    fn features_match_brute_force() {
        let mut rng = fastrand::Rng::with_seed(7);
        let patch: Vec<u8> = (0..PATCH_LEN).map(|_| rng.u8(..)).collect();
        let samples = Samples::from_patches(&[patch.clone(), patch.clone()].concat());
        let mean = patch.iter().map(|&p| f32::from(p)).sum::<f32>() / PATCH_LEN as f32;
        let variance = patch
            .iter()
            .map(|&p| (f32::from(p) - mean).powi(2))
            .sum::<f32>()
            / PATCH_LEN as f32;

        for feature in features::sample(&features::enumerate(), 500, &mut rng) {
            if feature.channel != facecascade::GRAY {
                continue;
            }

            let expected: f32 = feature
                .rects
                .iter()
                .map(|r| {
                    let mut sum = 0.0;

                    for y in r.y..r.y + r.h {
                        for x in r.x..r.x + r.w {
                            sum += f32::from(patch[usize::from(y) * WINDOW + usize::from(x)]);
                        }
                    }

                    sum * r.weight
                })
                .sum::<f32>()
                / variance.sqrt();
            let actual = CompiledFeature::new(&feature, LAYOUT).value(
                samples.tables(),
                TABLE_LEN,
                samples.inv_sigma(1),
            );

            assert!(
                (expected - actual).abs() < 1e-2,
                "{feature:?}: {expected} vs {actual}"
            );
        }
    }
}
