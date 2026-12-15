//! Merging of overlapping raw window hits into final detections.

use crate::detect::{Candidate, Detection, View};

/// Intersection over union of two squares given as `(x, y, size)`.
#[must_use]
pub fn iou(a: (f32, f32, f32), b: (f32, f32, f32)) -> f32 {
    let overlap_x = (a.0 + a.2).min(b.0 + b.2) - a.0.max(b.0);
    let overlap_y = (a.1 + a.2).min(b.1 + b.2) - a.1.max(b.1);

    if overlap_x <= 0.0 || overlap_y <= 0.0 {
        return 0.0;
    }

    let intersection = overlap_x * overlap_y;

    intersection / (a.2 * a.2 + b.2 * b.2 - intersection)
}

/// Running confidence-weighted sums of the members of one cluster.
struct Cluster {
    /// The strongest member; later candidates join if they overlap it enough.
    seed: Candidate,
    /// Sum of member confidences.
    weight: f32,
    /// Confidence-weighted sum of member x positions.
    x: f32,
    /// Confidence-weighted sum of member y positions.
    y: f32,
    /// Confidence-weighted sum of member sizes.
    size: f32,
    /// Confidence-weighted sum of member yaw angles in degrees.
    yaw: f32,
    /// Number of members.
    count: u32,
}

impl Cluster {
    /// Starts a cluster from its strongest member.
    fn new(seed: Candidate) -> Self {
        let mut cluster = Self {
            seed,
            weight: 0.0,
            x: 0.0,
            y: 0.0,
            size: 0.0,
            yaw: 0.0,
            count: 0,
        };
        cluster.add(&seed);

        cluster
    }

    /// Adds a member to the weighted sums.
    fn add(&mut self, candidate: &Candidate) {
        let weight = candidate.confidence.max(1e-3);

        self.weight += weight;
        self.x += weight * candidate.x;
        self.y += weight * candidate.y;
        self.size += weight * candidate.size;
        self.yaw += weight * candidate.yaw_deg;
        self.count += 1;
    }

    /// Collapses the cluster into one detection.
    fn finish(&self) -> Detection {
        let yaw_deg = self.yaw / self.weight;

        Detection {
            x: self.x / self.weight,
            y: self.y / self.weight,
            size: self.size / self.weight,
            confidence: self.seed.confidence,
            score: self.seed.score,
            view: View::from_yaw(yaw_deg),
            yaw_deg,
            roll_deg: 0.0,
            neighbors: self.count,
        }
    }
}

/// Groups overlapping candidates and returns one detection per group, strongest first.
///
/// Candidates are visited by descending confidence. Each one joins the first
/// cluster whose strongest member it overlaps with an [`iou`] of at least
/// `min_iou`, or starts a new cluster. Position, size and yaw of a detection are
/// confidence-weighted means over its members, which is what turns the five
/// discrete pose branches into a continuous yaw estimate. Clusters with fewer than
/// `min_neighbors` members are dropped: a real face fires at several neighboring
/// positions and scales, an accidental hit usually does not.
#[must_use]
pub fn merge_candidates(
    mut candidates: Vec<Candidate>,
    min_iou: f32,
    min_neighbors: u32,
) -> Vec<Detection> {
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));

    let mut clusters: Vec<Cluster> = Vec::new();

    for candidate in &candidates {
        let square = (candidate.x, candidate.y, candidate.size);
        let home = clusters
            .iter_mut()
            .find(|c| iou((c.seed.x, c.seed.y, c.seed.size), square) >= min_iou);

        match home {
            Some(cluster) => cluster.add(candidate),
            None => clusters.push(Cluster::new(*candidate)),
        }
    }

    clusters
        .iter()
        .filter(|c| c.count >= min_neighbors)
        .map(Cluster::finish)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shorthand for a candidate with the given square, confidence and yaw.
    fn candidate(x: f32, size: f32, confidence: f32, yaw_deg: f32) -> Candidate {
        Candidate {
            x,
            y: 0.0,
            size,
            score: confidence,
            confidence,
            yaw_deg,
        }
    }

    /// Identical squares overlap fully, disjoint ones not at all.
    #[test]
    fn iou_extremes() {
        assert!((iou((0.0, 0.0, 10.0), (0.0, 0.0, 10.0)) - 1.0).abs() < 1e-6);
        assert!(iou((0.0, 0.0, 10.0), (20.0, 0.0, 10.0)).abs() < 1e-6);
    }

    /// Two overlapping hits merge, the lone hit far away is dropped by the neighbor rule.
    #[test]
    fn merges_and_filters() {
        let hits = vec![
            candidate(0.0, 40.0, 0.9, 0.0),
            candidate(4.0, 40.0, 0.3, 40.0),
            candidate(300.0, 40.0, 0.8, 0.0),
        ];
        let merged = merge_candidates(hits, 0.3, 2);

        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].neighbors, 2);
        assert!((merged[0].yaw_deg - 10.0).abs() < 1e-4);
        assert!((merged[0].x - 1.0).abs() < 1e-4);
    }
}
