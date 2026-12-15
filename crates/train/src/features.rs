//! Enumeration of the Haar feature space of the detection window.

use facecascade::{CHANNELS, Feature, MAGNITUDE};

use crate::patch::WINDOW;

/// Smallest side of a feature cell in pixels; thinner cells mostly measure noise.
const MIN_CELL: usize = 2;

/// The layouts of bright cells inside a grid of equal cells.
#[derive(Debug, Clone, Copy)]
enum Layout {
    /// Two cells side by side, the left one bright.
    EdgeHorizontal,
    /// Two cells stacked, the top one bright.
    EdgeVertical,
    /// Three cells side by side, the middle one bright.
    LineHorizontal,
    /// Three cells stacked, the middle one bright.
    LineVertical,
    /// Three by three cells, the center one bright.
    Center,
    /// Two by two cells, the two on the main diagonal bright.
    Checker,
}

impl Layout {
    /// All layouts.
    const ALL: [Self; 6] = [
        Self::EdgeHorizontal,
        Self::EdgeVertical,
        Self::LineHorizontal,
        Self::LineVertical,
        Self::Center,
        Self::Checker,
    ];

    /// Number of cells per row and per column of the layout's grid.
    fn grid(self) -> (usize, usize) {
        match self {
            Self::EdgeHorizontal => (2, 1),
            Self::EdgeVertical => (1, 2),
            Self::LineHorizontal => (3, 1),
            Self::LineVertical => (1, 3),
            Self::Center => (3, 3),
            Self::Checker => (2, 2),
        }
    }

    /// Grid coordinates of the bright cells.
    fn bright(self) -> &'static [(usize, usize)] {
        match self {
            Self::EdgeHorizontal | Self::EdgeVertical => &[(0, 0)],
            Self::LineHorizontal => &[(1, 0)],
            Self::LineVertical => &[(0, 1)],
            Self::Center => &[(1, 1)],
            Self::Checker => &[(0, 0), (1, 1)],
        }
    }

    /// Builds the feature with cells of `cell` pixels and its grid's top-left corner at `at`.
    fn feature(self, at: (usize, usize), cell: (usize, usize)) -> Feature {
        let (columns, rows) = self.grid();
        let byte = |v: usize| u8::try_from(v).expect("coordinates fit the window");
        let outer = (
            byte(at.0),
            byte(at.1),
            byte(columns * cell.0),
            byte(rows * cell.1),
        );
        let bright: Vec<_> = self
            .bright()
            .iter()
            .map(|&(gx, gy)| {
                (
                    byte(at.0 + gx * cell.0),
                    byte(at.1 + gy * cell.1),
                    byte(cell.0),
                    byte(cell.1),
                )
            })
            .collect();

        Feature::contrast(outer, &bright)
    }
}

/// Appends the mean of every gradient channel over every rectangle of the window's interior.
///
/// The outermost pixel ring is left out: the gradient there depends on pixels
/// outside the window, which training patches do not have.
fn gradient_means(features: &mut Vec<Feature>) {
    let inner = WINDOW - 2;
    let byte = |v: usize| u8::try_from(v).expect("coordinates fit the window");

    for channel in MAGNITUDE..CHANNELS as u8 {
        for w in (MIN_CELL..=inner).step_by(2) {
            for h in (MIN_CELL..=inner).step_by(2) {
                for y in (1..=1 + inner - h).step_by(2) {
                    for x in (1..=1 + inner - w).step_by(2) {
                        features.push(Feature::mean(channel, (byte(x), byte(y), byte(w), byte(h))));
                    }
                }
            }
        }
    }
}

/// Returns the candidate features: gray contrasts of every layout, cell size and
/// position inside the window, and gradient channel means on a 2-pixel grid.
#[must_use]
pub fn enumerate() -> Vec<Feature> {
    let mut features = Vec::new();
    gradient_means(&mut features);

    for layout in Layout::ALL {
        let (columns, rows) = layout.grid();

        for cell_w in MIN_CELL..=WINDOW / columns {
            for cell_h in MIN_CELL..=WINDOW / rows {
                for y in 0..=WINDOW - rows * cell_h {
                    for x in 0..=WINDOW - columns * cell_w {
                        features.push(layout.feature((x, y), (cell_w, cell_h)));
                    }
                }
            }
        }
    }

    features
}

/// Draws `count` distinct features at random.
#[must_use]
pub fn sample(all: &[Feature], count: usize, rng: &mut fastrand::Rng) -> Vec<Feature> {
    rng.choose_multiple(all.iter().copied(), count)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The feature space is large and every feature stays inside the window.
    #[test]
    fn enumerates_inside_window() {
        let all = enumerate();

        assert!(all.len() > 50_000);
        assert!(all.iter().all(|f| {
            f.rects
                .iter()
                .all(|r| usize::from(r.x + r.w) <= WINDOW && usize::from(r.y + r.h) <= WINDOW)
        }));
    }
}
