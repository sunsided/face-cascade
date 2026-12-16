//! Locating the pupils near roughly known eye positions.
//!
//! The pose estimator sees the whole face in a few pixels, so its eye positions are off
//! by several image pixels. The iris is a dark disk: the gradients along its edge all
//! point away from its center. The pupil is where most of them agree, weighted by how
//! dark the place is (Timm and Barth, "Accurate Eye Centre Localisation by Means of
//! Gradients", 2011).

use crate::gray::GrayImage;

/// Side of the resampled eye region in pixels.
const SIDE: usize = 32;

/// Samples per region pixel and axis, against aliasing on large faces; a power of two.
const SUPERSAMPLE: usize = 2;

/// Side of the searched region in face sizes: the eye opening without the brow.
const EXTENT: f32 = 0.18;

/// Largest distance from the region center at which a pupil is accepted, in region sides.
const REACH: f32 = 0.34;

/// How far the expected position is typically off, in region sides.
///
/// Keeps the search from settling on the brow or the corner of the eye.
const EXPECTED_ERROR: f32 = 0.16;

/// Radius around a candidate within which gradients count, in region sides.
///
/// About one and a half times the radius of an iris. With a wider reach, a shadow in the
/// corner of the eye wins over the pupil when light comes from the side.
const IRIS_REACH: f32 = 0.2;

/// Faces below this size in pixels have too small an iris to find.
const MIN_FACE: f32 = 80.0;

/// Gradients weaker than this share of the strongest are ignored.
const WEAK_GRADIENT: f32 = 0.3;

/// Score (agreement times darkness and likeliness), in `0..=1`, below which no pupil is reported.
const MIN_AGREEMENT: f32 = 0.1;

/// A strong gradient: position and unit direction toward the brighter side.
struct Edge {
    /// Horizontal position in region pixels.
    x: f32,
    /// Vertical position in region pixels.
    y: f32,
    /// Horizontal part of the direction.
    dx: f32,
    /// Vertical part of the direction.
    dy: f32,
}

/// Finds the pupil near `eye` of a face with the given size and roll.
///
/// Returns `None` if the face is too small or no round dark spot stands out, for
/// example behind reflecting glasses or closed lids.
pub fn find(
    image: &GrayImage,
    eye: (f32, f32),
    face_size: f32,
    roll_deg: f32,
) -> Option<(f32, f32)> {
    if face_size < MIN_FACE {
        return None;
    }

    let samples = SIDE * SUPERSAMPLE;
    let extent = EXTENT * face_size;
    let region = image
        .rotated(eye, samples, samples, extent / samples as f32, roll_deg)
        .shrunk(SIDE, SIDE);
    let edges = strong_edges(&region);
    let (x, y) = best_center(&region, &edges)?;
    let to_image = extent / SIDE as f32;
    let (u, v) = (
        (x + 0.5 - SIDE as f32 / 2.0) * to_image,
        (y + 0.5 - SIDE as f32 / 2.0) * to_image,
    );
    let (sin, cos) = roll_deg.to_radians().sin_cos();

    Some((eye.0 + u * cos - v * sin, eye.1 + u * sin + v * cos))
}

/// The gradients that are strong enough to outline something.
fn strong_edges(region: &GrayImage) -> Vec<Edge> {
    let at = |x: usize, y: usize| f32::from(region.data()[y * SIDE + x]);
    let inner = 1..SIDE - 1;
    let gradients: Vec<(usize, usize, f32, f32)> = inner
        .clone()
        .flat_map(|y| inner.clone().map(move |x| (x, y)))
        .map(|(x, y)| {
            (
                x,
                y,
                at(x + 1, y) - at(x - 1, y),
                at(x, y + 1) - at(x, y - 1),
            )
        })
        .collect();
    let strongest = gradients
        .iter()
        .map(|&(_, _, gx, gy)| gx.hypot(gy))
        .fold(0.0, f32::max);

    gradients
        .into_iter()
        .filter_map(|(x, y, gx, gy)| {
            let length = gx.hypot(gy);

            (length > WEAK_GRADIENT * strongest && length > 0.0).then(|| Edge {
                x: x as f32,
                y: y as f32,
                dx: gx / length,
                dy: gy / length,
            })
        })
        .collect()
}

/// The place most edges point away from, refined to a fraction of a pixel.
fn best_center(region: &GrayImage, edges: &[Edge]) -> Option<(f32, f32)> {
    let brightest = f32::from(*region.data().iter().max()?).max(1.0);
    let prior = |x: usize, y: usize| plausibility(region, brightest, x, y);
    let score = |x: usize, y: usize| prior(x, y) * agreement(edges, x as f32, y as f32);
    let inner = 2..SIDE - 2;
    let mut candidates: Vec<(f32, usize, usize)> = inner
        .clone()
        .flat_map(|y| inner.clone().map(move |x| (x, y)))
        .map(|(x, y)| (prior(x, y), x, y))
        .collect();
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut best = (0.0, 0, 0);

    for (prior, x, y) in candidates {
        // The agreement is at most one, so nothing after this can win anymore.
        if prior <= best.0 {
            break;
        }

        let score = prior * agreement(edges, x as f32, y as f32);

        if score > best.0 {
            best = (score, x, y);
        }
    }

    let (peak, x, y) = best;

    (peak > MIN_AGREEMENT).then(|| {
        (
            x as f32 + peak_offset(score(x - 1, y), peak, score(x + 1, y)),
            y as f32 + peak_offset(score(x, y - 1), peak, score(x, y + 1)),
        )
    })
}

/// How well `(x, y)` qualifies before looking at the edges, in `0..=1`: dark and near the middle.
fn plausibility(region: &GrayImage, brightest: f32, x: usize, y: usize) -> f32 {
    let middle = (SIDE - 1) as f32 / 2.0;
    let off = (x as f32 - middle).hypot(y as f32 - middle) / SIDE as f32;

    if off > REACH {
        return 0.0;
    }

    let likely = (-0.5 * (off / EXPECTED_ERROR).powi(2)).exp();

    likely * (1.0 - darkness_level(region, x, y) / brightest)
}

/// Mean gray level of the 3x3 pixels around `(x, y)`, which must not touch the border.
fn darkness_level(region: &GrayImage, x: usize, y: usize) -> f32 {
    let sum: u32 = (y - 1..=y + 1)
        .flat_map(|row| &region.data()[row * SIDE + x - 1..=row * SIDE + x + 1])
        .map(|&pixel| u32::from(pixel))
        .sum();

    sum as f32 / 9.0
}

/// How well the edges within iris reach point away from `(x, y)`, in `0..=1`.
fn agreement(edges: &[Edge], x: f32, y: f32) -> f32 {
    let (mut sum, mut count) = (0.0, 0.0f32);

    for edge in edges {
        let (dx, dy) = (edge.x - x, edge.y - y);
        let distance = dx.hypot(dy);

        if distance < 1.0 || distance > IRIS_REACH * SIDE as f32 {
            continue;
        }

        let along = ((dx * edge.dx + dy * edge.dy) / distance).max(0.0);
        sum += along * along;
        count += 1.0;
    }

    // A handful of edges may agree by chance, so few of them count less.
    sum / count.max(SIDE as f32)
}

/// Offset of the peak of a parabola through three neighboring values, the middle one highest.
fn peak_offset(before: f32, peak: f32, after: f32) -> f32 {
    let curvature = before - 2.0 * peak + after;

    if curvature < 0.0 && before > 0.0 && after > 0.0 {
        (0.5 * (before - after) / curvature).clamp(-0.5, 0.5)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dark disk as large as an iris is found more closely than where the search started.
    #[test]
    fn finds_dark_disk() {
        let (cx, cy) = (104.0f32, 97.0f32);
        let data = (0..200 * 200).map(|i| {
            let distance = ((i % 200) as f32 - cx).hypot((i / 200) as f32 - cy);
            (60.0 + 140.0 * ((distance - 4.0) / 2.0).clamp(0.0, 1.0)) as u8
        });
        let image = GrayImage::new(200, 200, data.collect()).unwrap();
        let (x, y) = find(&image, (102.5, 99.0), 200.0, 25.0).unwrap();

        // The start is 2.5 pixels off.
        assert!((x - cx - 0.5).hypot(y - cy - 0.5) < 1.75, "{x} {y}");
    }

    /// Nothing is reported on a flat image or a tiny face.
    #[test]
    fn refuses_flat_or_small() {
        let image = GrayImage::new(200, 200, vec![120; 40_000]).unwrap();

        assert!(find(&image, (100.0, 100.0), 200.0, 0.0).is_none());
        assert!(find(&image, (100.0, 100.0), 40.0, 0.0).is_none());
    }
}
