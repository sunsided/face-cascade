//! Cascades resolved against the memory layout of one integral image.

use crate::feature::{Feature, Rect};
use crate::integral::Layout;
use crate::model::{Cascade, Weak};

/// A [`Feature`] with its rectangles turned into integral-table offsets.
///
/// The offsets depend on the row stride of the table, so a compiled feature is only
/// valid for integral images of the width it was compiled for.
#[derive(Debug, Clone, Copy)]
pub struct CompiledFeature {
    /// Offsets of the four corners of each rectangle relative to the window origin.
    ///
    /// Ordered bottom-right, top-right, bottom-left, top-left per rectangle.
    corners: [[u32; 4]; 3],
    /// Weight of each rectangle.
    weights: [f32; 3],
    /// Whether the third rectangle is in use.
    three: bool,
}

impl CompiledFeature {
    /// Resolves `feature` for integral tables of the given layout.
    #[must_use]
    pub fn new(feature: &Feature, layout: Layout) -> Self {
        let channel = usize::from(feature.channel) * layout.plane;

        Self {
            corners: feature
                .rects
                .map(|r| corner_offsets(r, layout.stride, channel)),
            weights: feature.rects.map(|r| r.weight),
            three: feature.len() == 3,
        }
    }

    /// Normalized feature value of the window at table index `origin`.
    ///
    /// `inv_sigma` comes from [`Integral::inv_sigma`](crate::Integral::inv_sigma).
    ///
    /// # Panics
    ///
    /// Panics if the window reaches outside the table.
    #[inline]
    #[must_use]
    pub fn value(&self, sums: &[u32], origin: usize, inv_sigma: f32) -> f32 {
        let mut value = self.weights[0] * rect_sum(sums, origin, &self.corners[0])
            + self.weights[1] * rect_sum(sums, origin, &self.corners[1]);

        if self.three {
            value += self.weights[2] * rect_sum(sums, origin, &self.corners[2]);
        }

        value * inv_sigma
    }
}

/// A weak learner paired with its compiled feature.
#[derive(Debug, Clone)]
struct CompiledWeak {
    /// The feature resolved against the table layout.
    feature: CompiledFeature,
    /// The learner the feature belongs to; holds the vote table and thresholds.
    weak: Weak,
}

impl CompiledWeak {
    /// Resolves `weak` for integral tables of the given layout.
    fn new(weak: &Weak, layout: Layout, window: u8, mirror: bool) -> Self {
        let feature = if mirror {
            weak.feature.mirrored(window)
        } else {
            weak.feature
        };

        Self {
            feature: CompiledFeature::new(&feature, layout),
            weak: Weak { feature, ..*weak },
        }
    }
}

/// Table offsets of the four corners of `rect` for the given row stride and channel offset.
fn corner_offsets(rect: Rect, stride: usize, channel: usize) -> [u32; 4] {
    let (x, y) = (usize::from(rect.x), usize::from(rect.y));
    let (w, h) = (usize::from(rect.w), usize::from(rect.h));
    let top = channel + y * stride + x;
    let bottom = channel + (y + h) * stride + x;

    [bottom + w, top + w, bottom, top].map(|offset| offset as u32)
}

/// Pixel sum of one rectangle of the window at table index `origin`.
#[inline]
fn rect_sum(sums: &[u32], origin: usize, corners: &[u32; 4]) -> f32 {
    let at = |i: usize| sums[origin + corners[i] as usize];

    at(0)
        .wrapping_sub(at(1))
        .wrapping_sub(at(2))
        .wrapping_add(at(3)) as f32
}

/// A [`Cascade`] prepared for fast evaluation on integral images of one layout.
///
/// Compiling is cheap (a few additions per weak learner), so the detector simply
/// recompiles for every pyramid level.
#[derive(Debug, Clone, Default)]
pub struct CompiledCascade {
    /// The weak learners in evaluation order.
    weaks: Vec<CompiledWeak>,
}

impl CompiledCascade {
    /// Compiles `cascade` for integral tables of the given layout.
    ///
    /// With `mirror` set, every feature is flipped left to right inside the
    /// `window`-sized detection window, which turns a right-facing detector into a
    /// left-facing one.
    #[must_use]
    pub fn new(cascade: &Cascade, layout: Layout, window: u8, mirror: bool) -> Self {
        let weaks = cascade
            .weaks
            .iter()
            .map(|weak| CompiledWeak::new(weak, layout, window, mirror))
            .collect();

        Self { weaks }
    }

    /// Runs the cascade on the window at table index `origin`.
    ///
    /// The running score starts at `initial`: zero for a root cascade, the root's
    /// final score for a pose branch, so that a branch builds on the evidence the
    /// root already gathered. Returns the final score, or `None` as soon as a weak
    /// learner rejects. `inv_sigma` comes from
    /// [`Integral::inv_sigma`](crate::Integral::inv_sigma).
    ///
    /// # Panics
    ///
    /// Panics if the window reaches outside the table.
    #[inline]
    #[must_use]
    pub fn score(&self, sums: &[u32], origin: usize, inv_sigma: f32, initial: f32) -> Option<f32> {
        let mut score = initial;

        for compiled in &self.weaks {
            let value = compiled.feature.value(sums, origin, inv_sigma);
            score += compiled.weak.lut[compiled.weak.bin(value)];

            if score < compiled.weak.reject {
                return None;
            }
        }

        Some(score)
    }

    /// Writes the running score after every weak learner into `out`, ignoring rejection.
    ///
    /// The running score starts at `initial`, as in [`CompiledCascade::score`].
    ///
    /// Used by the trainer to tune rejection thresholds.
    ///
    /// # Panics
    ///
    /// Panics if the window reaches outside the table.
    pub fn trace(
        &self,
        sums: &[u32],
        origin: usize,
        inv_sigma: f32,
        initial: f32,
        out: &mut Vec<f32>,
    ) {
        let mut score = initial;
        out.clear();

        for compiled in &self.weaks {
            let value = compiled.feature.value(sums, origin, inv_sigma);
            score += compiled.weak.lut[compiled.weak.bin(value)];
            out.push(score);
        }
    }

    /// Number of weak learners.
    #[must_use]
    pub fn len(&self) -> usize {
        self.weaks.len()
    }

    /// Whether the cascade has no weak learners and therefore accepts everything.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.weaks.is_empty()
    }
}
