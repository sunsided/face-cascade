//! Haar-like features: weighted sums of a few axis-aligned rectangles.

use serde::{Deserialize, Serialize};

use crate::integral::{GRAY, MAGNITUDE, ORIENTATIONS};

/// An axis-aligned rectangle inside the detection window with a weight.
///
/// Coordinates are in window pixels with the origin at the top-left corner.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct Rect {
    /// Left edge in window pixels.
    pub x: u8,
    /// Top edge in window pixels.
    pub y: u8,
    /// Width in pixels; zero marks an unused slot.
    pub w: u8,
    /// Height in pixels; zero marks an unused slot.
    pub h: u8,
    /// Factor applied to the pixel sum of this rectangle.
    pub weight: f32,
}

impl Rect {
    /// Number of pixels covered.
    #[must_use]
    pub fn area(&self) -> usize {
        usize::from(self.w) * usize::from(self.h)
    }
}

/// A Haar-like feature: up to three weighted rectangle sums over one channel.
///
/// On the gray channel, the weights are chosen so that the value is the difference
/// between the mean intensities of a bright and a dark part; it is zero on a flat
/// patch. On the gradient channels a single rectangle is useful too: its mean says
/// how much edge of a given orientation the region holds. Dividing by the window's
/// standard deviation (see [`Integral::inv_sigma`](crate::Integral::inv_sigma))
/// makes either kind contrast-invariant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Feature {
    /// Channel the rectangles are summed over, below [`CHANNELS`](crate::CHANNELS).
    pub channel: u8,
    /// The rectangles. Unused trailing slots have zero size and zero weight.
    pub rects: [Rect; 3],
}

impl Feature {
    /// Builds a feature that is the mean of `channel` over the rectangle `(x, y, w, h)`.
    #[must_use]
    pub fn mean(channel: u8, area: (u8, u8, u8, u8)) -> Self {
        let mut rects = [Rect::default(); 3];
        rects[0] = rect(area, 1.0 / (f32::from(area.2) * f32::from(area.3)));

        Self { channel, rects }
    }

    /// Builds a gray-channel feature from an enclosing rectangle and the bright rectangles inside it.
    ///
    /// The value is `mean(bright) - mean(rest of outer)`. `bright` holds one or two
    /// disjoint rectangles of equal size inside `outer`, given as `(x, y, w, h)`.
    ///
    /// # Panics
    ///
    /// Panics if `bright` is empty, has more than two entries, or covers all of `outer`.
    #[must_use]
    pub fn contrast(outer: (u8, u8, u8, u8), bright: &[(u8, u8, u8, u8)]) -> Self {
        assert!(
            matches!(bright.len(), 1 | 2),
            "one or two bright rectangles"
        );

        let area = |r: (u8, u8, u8, u8)| f32::from(r.2) * f32::from(r.3);
        let bright_area: f32 = bright.iter().map(|&r| area(r)).sum();
        let dark_area = area(outer) - bright_area;
        assert!(
            dark_area > 0.0,
            "the bright part must not cover the outer rectangle"
        );

        // mean(bright) - mean(dark) = S_b / A_b - (S_o - S_b) / A_d
        let mut rects = [Rect::default(); 3];
        rects[0] = rect(outer, -1.0 / dark_area);

        for (slot, &r) in rects[1..].iter_mut().zip(bright) {
            *slot = rect(r, 1.0 / bright_area + 1.0 / dark_area);
        }

        Self {
            channel: GRAY,
            rects,
        }
    }

    /// Returns the feature flipped left to right inside a window of side `window`.
    ///
    /// Flipping an image turns an edge at angle `a` into one at `180 - a` degrees,
    /// so features on orientation channels also move to the opposite bin.
    #[must_use]
    pub fn mirrored(&self, window: u8) -> Self {
        let mut rects = self.rects;

        for r in &mut rects {
            if r.w > 0 {
                r.x = window - r.x - r.w;
            }
        }

        let first_bin = MAGNITUDE + 1;
        let channel = if self.channel >= first_bin {
            first_bin + (ORIENTATIONS as u8 - 1) - (self.channel - first_bin)
        } else {
            self.channel
        };

        Self { channel, rects }
    }

    /// Number of rectangles in use.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rects.iter().filter(|r| r.w > 0).count()
    }

    /// Whether the feature has no rectangles, which never happens for built features.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Converts an `(x, y, w, h)` tuple and a weight into a [`Rect`].
fn rect(r: (u8, u8, u8, u8), weight: f32) -> Rect {
    Rect {
        x: r.0,
        y: r.1,
        w: r.2,
        h: r.3,
        weight,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirroring moves rectangles to the opposite side and is its own inverse.
    #[test]
    fn mirror_is_involution() {
        let feature = Feature::contrast((2, 3, 8, 4), &[(2, 3, 4, 4)]);
        let mirrored = feature.mirrored(24);

        assert_eq!(mirrored.rects[0].x, 14);
        assert_eq!(mirrored.rects[1].x, 18);
        assert_eq!(mirrored.mirrored(24), feature);
    }

    /// Mirroring swaps orientation bins end to end and leaves gray and magnitude alone.
    #[test]
    fn mirror_swaps_orientation_bins() {
        let area = (1, 1, 4, 4);

        assert_eq!(
            Feature::mean(MAGNITUDE + 1, area).mirrored(24).channel,
            MAGNITUDE + 6
        );
        assert_eq!(
            Feature::mean(MAGNITUDE + 3, area).mirrored(24).channel,
            MAGNITUDE + 4
        );
        assert_eq!(
            Feature::mean(MAGNITUDE, area).mirrored(24).channel,
            MAGNITUDE
        );
    }

    /// The weights cancel on a flat patch: sum of weight times area is zero.
    #[test]
    fn weights_are_mean_free() {
        let feature = Feature::contrast((0, 0, 9, 9), &[(3, 3, 3, 3)]);
        let total: f32 = feature
            .rects
            .iter()
            .map(|r| r.weight * r.area() as f32)
            .sum();

        assert!(total.abs() < 1e-5);
        assert_eq!(feature.len(), 2);
    }
}
