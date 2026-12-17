//! Integer-only cascade evaluation, for targets without a floating-point unit.
//!
//! The float model is quantized once into [`FixedWeak`]s; scanning then uses only
//! 32-bit integer adds, multiplies and shifts per weak learner. Scores use the fixed
//! scale [`SCORE_ONE`].
//!
//! A weak learner's bin is `floor((v / σ - lo) * inv_step)`, with `v = N / D` the
//! raw feature value (integer numerator `N` over the window's rectangle sums,
//! integer denominator `D`, see [`Feature::integer_weights`]) and `σ` the window's
//! standard deviation. It is computed as
//!
//! ```text
//! M   = mulh(N << s, C)    = v * inv_step * 2^f        C = inv_step / D * 2^(32 + f - s)
//! P   = mulh(M, R)         = v / σ * inv_step * 2^(f-1)   R = 2^31 / σ  (per window)
//! bin = (P - L) >> (f - 1)                             L = lo * inv_step * 2^(f-1)
//! ```
//!
//! where `mulh(a, b)` is the upper half of the 64-bit product, one instruction on
//! 32-bit RISC-V. The shift `s` and the fraction bits `f` are chosen per weak
//! learner so that no intermediate value leaves the `i32` range.

use crate::compiled::{corner_offsets, rect_sum};
use crate::feature::Feature;
use crate::integral::Layout;
use crate::model::{BINS, Cascade, Weak};

/// Score units per unit of float score: scores are fixed point with 13 fraction bits.
///
/// Votes stay within about ±3.2 (see the trainer's smoothing), so a vote table
/// fits in `i16`; the longest cascades stay far below the `i32` limit.
pub const SCORE_ONE: i32 = 1 << 13;

/// Largest side of a detection window the integer path supports.
///
/// Above it, the numerator of the largest feature could leave the `i32` range.
pub const MAX_WINDOW: u8 = 64;

/// Largest value of any channel: gray reaches 255, the gradient magnitude
/// `long + short / 2` reaches 255 + 127.
const MAX_CHANNEL: i64 = 382;

/// Most fraction bits of `M`; each learner uses as many as its value range allows.
const FRACTION_BITS: u32 = 24;

/// Converts a fixed-point score to a float score.
#[must_use]
pub fn score_to_f32(units: i32) -> f32 {
    units as f32 / SCORE_ONE as f32
}

/// Converts a float score to the nearest fixed-point score, saturating at the `i32` range.
#[must_use]
pub fn score_from_f32(score: f32) -> i32 {
    (score * SCORE_ONE as f32).round() as i32
}

/// Rounds a float vote or score to the nearest value the fixed-point scale holds exactly.
///
/// The trainer snaps its votes to this grid, so that its float sums equal the
/// detector's integer sums exactly.
#[must_use]
pub fn on_score_grid(score: f32) -> f32 {
    score_to_f32(score_from_f32(score))
}

/// Upper half of the 64-bit product of `a` and `b`, rounded toward negative infinity.
#[inline]
fn mulh(a: i32, b: i32) -> i32 {
    // The product of two i32 shifted right by 32 always fits in an i32.
    ((i64::from(a) * i64::from(b)) >> 32) as i32
}

/// A weak learner quantized for integer evaluation, independent of any table layout.
#[derive(Debug, Clone, Copy)]
pub struct FixedWeak {
    /// The feature, kept to resolve table offsets per layout.
    feature: Feature,
    /// Integer rectangle weights `n_i << s`; zero for unused rectangles.
    weights: [i32; 3],
    /// Whether the third rectangle is in use.
    three: bool,
    /// Multiplier `C` that turns the shifted numerator into `v * inv_step * 2^f`.
    scale: i32,
    /// Bin offset `L = lo * inv_step * 2^(f-1)`, rounded down.
    offset: i32,
    /// `f - 1`, the fraction bits of `P`; at least zero.
    shift: u8,
    /// Votes in units of [`SCORE_ONE`].
    lut: [i16; BINS],
    /// Rejection threshold in units of [`SCORE_ONE`], rounded down so it never
    /// rejects a window the float threshold keeps.
    reject: i32,
}

impl FixedWeak {
    /// Quantizes `weak`.
    ///
    /// # Panics
    ///
    /// Panics if the feature's weights have no integer form (see
    /// [`Feature::integer_weights`]); [`Model::from_bytes`](crate::Model::from_bytes)
    /// rejects such models.
    #[must_use]
    pub fn new(weak: &Weak) -> Self {
        let (numerators, denominator) = weak
            .feature
            .integer_weights()
            .expect("features are means or contrasts");
        let inv_step = f64::from(weak.inv_step);
        let largest = MAX_CHANNEL * i64::from(denominator);
        // Keep |N << s| <= MAX_CHANNEL * D * 2^s below 2^31.
        let s = 30 - largest.ilog2();
        let mut f = FRACTION_BITS;

        while f > 1
            && MAX_CHANNEL as f64 * inv_step.abs() * f64::from(1u32 << f) >= f64::from(1u32 << 29)
        {
            f -= 1;
        }

        // Float-to-int casts saturate, so degenerate learners cannot overflow later.
        let scale =
            (inv_step / f64::from(denominator) * 2f64.powi((32 + f - s) as i32)).round() as i32;
        let limit = f64::from(1u32 << 29);
        let offset = (f64::from(weak.lo) * inv_step * f64::from(1u32 << (f - 1)))
            .floor()
            .clamp(-limit, limit) as i32;

        Self {
            feature: weak.feature,
            weights: numerators.map(|n| n << s),
            three: weak.feature.len() == 3,
            scale,
            offset,
            shift: (f - 1) as u8,
            lut: weak
                .lut
                .map(|vote| (vote * SCORE_ONE as f32).round() as i16),
            reject: (weak.reject * SCORE_ONE as f32).floor() as i32,
        }
    }

    /// Bin of a window given its shifted feature numerator and its `norm`.
    ///
    /// `sum` is `Σ weights_i * S_i` over the rectangle sums `S_i`, wrapped to
    /// `i32`; `norm` comes from [`Integral::norm`](crate::Integral::norm).
    #[inline]
    #[must_use]
    pub fn bin(&self, sum: i32, norm: i32) -> usize {
        let position = mulh(mulh(sum, self.scale), norm);

        // The clamp keeps the cast in range.
        ((position - self.offset) >> self.shift).clamp(0, BINS as i32 - 1) as usize
    }
}

/// Quantizes every weak learner of `cascade`.
#[must_use]
pub fn quantize(cascade: &Cascade) -> Vec<FixedWeak> {
    cascade.weaks.iter().map(FixedWeak::new).collect()
}

/// A quantized weak learner with its rectangles resolved to table offsets.
#[derive(Debug, Clone, Copy)]
struct Entry {
    /// Corner offsets per rectangle, as in [`CompiledFeature`](crate::CompiledFeature).
    corners: [[u32; 4]; 3],
    /// The quantized learner.
    weak: FixedWeak,
}

impl Entry {
    /// Shifted feature numerator of the window at table index `origin`.
    #[inline]
    fn sum(&self, sums: &[u32], origin: usize) -> i32 {
        let term = |i: usize| {
            self.weak.weights[i].wrapping_mul(rect_sum(sums, origin, &self.corners[i]) as i32)
        };
        // Single terms may wrap; the total fits in an i32, so it comes out exact.
        let mut sum = term(0).wrapping_add(term(1));

        if self.weak.three {
            sum = sum.wrapping_add(term(2));
        }

        sum
    }
}

/// A quantized cascade resolved against the table layout of one pyramid level.
#[derive(Debug, Clone, Default)]
pub struct FixedCascade {
    /// The learners in evaluation order.
    entries: Vec<Entry>,
}

impl FixedCascade {
    /// Resolves the quantized learners `weaks` for tables of the given layout.
    ///
    /// With `mirror` set, every feature is flipped left to right inside the
    /// `window`-sized detection window. Mirroring keeps the rectangle order and
    /// areas, so the integer constants stay valid.
    #[must_use]
    pub fn new(weaks: &[FixedWeak], layout: Layout, window: u8, mirror: bool) -> Self {
        let entries = weaks
            .iter()
            .map(|weak| {
                let feature = if mirror {
                    weak.feature.mirrored(window)
                } else {
                    weak.feature
                };
                let channel = usize::from(feature.channel) * layout.plane;

                Entry {
                    corners: feature
                        .rects
                        .map(|r| corner_offsets(r, layout.stride, channel)),
                    weak: *weak,
                }
            })
            .collect();

        Self { entries }
    }

    /// Quantizes and resolves `cascade` in one step; see [`FixedCascade::new`].
    #[must_use]
    pub fn from_cascade(cascade: &Cascade, layout: Layout, window: u8, mirror: bool) -> Self {
        Self::new(&quantize(cascade), layout, window, mirror)
    }

    /// Runs the cascade on the window at table index `origin`.
    ///
    /// The running score starts at `initial`, in units of [`SCORE_ONE`], as in
    /// [`CompiledCascade::score`](crate::CompiledCascade::score). Returns the final
    /// score, or `None` as soon as a learner rejects.
    ///
    /// # Panics
    ///
    /// Panics if the window reaches outside the table.
    #[inline]
    #[must_use]
    pub fn score(&self, sums: &[u32], origin: usize, norm: i32, initial: i32) -> Option<i32> {
        let mut score = initial;

        for entry in &self.entries {
            let bin = entry.weak.bin(entry.sum(sums, origin), norm);
            score += i32::from(entry.weak.lut[bin]);

            if score < entry.weak.reject {
                return None;
            }
        }

        Some(score)
    }

    /// Bin learner `learner` puts the window at table index `origin` in.
    ///
    /// Used by the trainer to bin samples exactly as the detector does.
    ///
    /// # Panics
    ///
    /// Panics if `learner` is out of range or the window reaches outside the table.
    #[must_use]
    pub fn bin(&self, learner: usize, sums: &[u32], origin: usize, norm: i32) -> usize {
        let entry = &self.entries[learner];

        entry.weak.bin(entry.sum(sums, origin), norm)
    }

    /// Writes the running score after every learner into `out`, ignoring rejection.
    ///
    /// Used by the trainer to tune rejection thresholds on the scores the
    /// detector actually computes.
    ///
    /// # Panics
    ///
    /// Panics if the window reaches outside the table.
    pub fn trace(&self, sums: &[u32], origin: usize, norm: i32, initial: i32, out: &mut Vec<i32>) {
        let mut score = initial;
        out.clear();

        for entry in &self.entries {
            score += i32::from(entry.weak.lut[entry.weak.bin(entry.sum(sums, origin), norm)]);
            out.push(score);
        }
    }

    /// Number of weak learners.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cascade has no weak learners and therefore accepts everything.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GrayImage, Integral};

    /// A learner over `feature` with the given bin range and a vote equal to the bin index.
    fn weak(feature: Feature, lo: f32, inv_step: f32) -> Weak {
        Weak {
            feature,
            lo,
            inv_step,
            lut: core::array::from_fn(|b| b as f32 / 8.0),
            reject: f32::NEG_INFINITY,
        }
    }

    /// A 24x24 image of pseudo-random pixels with the given contrast around mid-gray.
    fn patch(seed: u64, contrast: u32) -> GrayImage {
        let mut state = seed;
        let data = (0..576)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let noise = (state >> 33) as u32 % (2 * contrast + 1);
                (128 + noise - contrast).min(255) as u8
            })
            .collect();

        GrayImage::new(24, 24, data).unwrap()
    }

    /// Exact bin position `(v / σ - lo) * inv_step` in f64 from the pixel sums.
    ///
    /// Works on the gray channel only, straight from the pixels of `image`.
    fn exact_position(weak: &Weak, image: &GrayImage) -> f64 {
        let pixel = |x: u8, y: u8| f64::from(image.data()[usize::from(y) * 24 + usize::from(x)]);
        let (numerators, denominator) = weak.feature.integer_weights().unwrap();
        let numerator: f64 = weak
            .feature
            .rects
            .iter()
            .zip(numerators)
            .map(|(r, n)| {
                let sum: f64 = (r.y..r.y + r.h)
                    .flat_map(|y| (r.x..r.x + r.w).map(move |x| (x, y)))
                    .map(|(x, y)| pixel(x, y))
                    .sum();

                f64::from(n) * sum
            })
            .sum();
        let value = numerator / f64::from(denominator);
        let pixels = image.data().iter().map(|&p| f64::from(p));
        let mean = pixels.clone().sum::<f64>() / 576.0;
        let variance = pixels.map(|p| (p - mean).powi(2)).sum::<f64>() / 576.0;
        let sigma = variance.sqrt().max(2.0);

        (value / sigma - f64::from(weak.lo)) * f64::from(weak.inv_step)
    }

    /// Integer bins equal the exact bins, except within a hair of a bin edge.
    #[test]
    fn bins_match_exact_math() {
        let features = [
            Feature::mean(0, (2, 3, 10, 7)),
            Feature::mean(0, (0, 0, 24, 24)),
            Feature::contrast((0, 0, 24, 24), &[(0, 0, 12, 24)]),
            Feature::contrast((4, 4, 18, 9), &[(4, 4, 6, 9), (16, 4, 6, 9)]),
            Feature::contrast((0, 0, 24, 24), &[(0, 0, 23, 24)]),
        ];
        let ranges = [
            (-2.0, 4.0),
            (0.0, 0.5),
            (-1.0, 74.0),
            (-30.0, 0.05),
            (0.3, 300.0),
        ];
        let mut checked = 0;

        for seed in 0..40 {
            for contrast in [0, 1, 3, 20, 127] {
                let image = patch(seed, contrast);
                let integral = Integral::new(&image);
                let norm = integral.norm(0, 24);

                for &feature in &features {
                    for &(lo, inv_step) in &ranges {
                        let weak = weak(feature, lo, inv_step);
                        let fixed = FixedCascade::new(
                            &[FixedWeak::new(&weak)],
                            integral.layout(),
                            24,
                            false,
                        );
                        let entry = &fixed.entries[0];
                        let bin = entry.weak.bin(entry.sum(integral.sums(), 0), norm);
                        let position = exact_position(&weak, &image);
                        let expected = position.floor().clamp(0.0, BINS as f64 - 1.0) as usize;
                        let near_edge = (position - position.round()).abs() < 4e-3;

                        assert!(
                            bin == expected || near_edge,
                            "{feature:?} {lo} {inv_step}: {bin} vs {position}"
                        );
                        checked += 1;
                    }
                }
            }
        }

        assert_eq!(checked, 40 * 5 * 5 * 5);
    }

    /// Extreme windows and steep learners stay in range instead of overflowing.
    #[test]
    fn extremes_do_not_overflow() {
        let features = [
            Feature::contrast((0, 0, 24, 24), &[(0, 0, 1, 1)]),
            Feature::contrast((0, 0, 24, 24), &[(0, 0, 23, 24)]),
            Feature::mean(1, (0, 0, 24, 24)),
        ];

        for pixels in [0u8, 255] {
            let mut data = vec![pixels; 576];
            data[0] = 255 - pixels;
            let integral = Integral::new(&GrayImage::new(24, 24, data).unwrap());

            for feature in features {
                for inv_step in [1e-3, 1.0, 74.0, 16_000.0, f32::INFINITY] {
                    let mut weak = weak(feature, -1.0, inv_step);
                    weak.reject = f32::NEG_INFINITY;
                    let fixed =
                        FixedCascade::new(&[FixedWeak::new(&weak)], integral.layout(), 24, false);

                    assert!(
                        fixed
                            .score(integral.sums(), 0, integral.norm(0, 24), 0)
                            .is_some()
                    );
                }
            }
        }
    }

    /// An empty cascade accepts and keeps the initial score.
    #[test]
    fn empty_cascade_passes() {
        let integral = Integral::new(&patch(1, 10));

        assert_eq!(
            FixedCascade::default().score(integral.sums(), 0, 0, 77),
            Some(77)
        );
    }

    /// Votes and thresholds land on the fixed score scale; a never-rejecting learner stays so.
    #[test]
    fn scores_use_fixed_scale() {
        let mut weak = weak(Feature::mean(0, (0, 0, 24, 24)), 0.0, 1.0);
        weak.lut = [0.5; BINS];
        weak.reject = 0.25;
        let fixed = FixedWeak::new(&weak);

        assert_eq!(fixed.lut[0], 4096);
        assert_eq!(fixed.reject, 2048);

        weak.reject = f32::NEG_INFINITY;
        assert_eq!(FixedWeak::new(&weak).reject, i32::MIN);
    }
}
