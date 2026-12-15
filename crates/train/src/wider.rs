//! Parser for WIDER FACE annotations in the `RetinaFace` `label.txt` format.
//!
//! Each image starts with a `# relative/path.jpg` line, followed by one line per
//! face: `x y w h` and, when the face could be annotated, five landmarks as
//! `x y flag` triples (left eye, right eye, nose, left and right mouth corner).

use std::path::Path;

use anyhow::Context;

/// Slope that maps the pose proxy [`Face::turn`] to a yaw angle in degrees.
///
/// Read off contact sheets: a proxy of 0.55 is a full profile.
const DEGREES_PER_TURN: f32 = 150.0;

/// Slope that maps the sine-like nose offset of [`Face::pitch_deg`] to degrees.
///
/// The nose tip stands out of the plane through eyes and mouth by about half the
/// eye-to-mouth distance, so it shifts by about `0.5 * tan(pitch)` of that distance.
const DEGREES_PER_NOD: f32 = 115.0;

/// Nose offset from the eye-mouth midpoint of a level face: the median over frontal WIDER faces.
const LEVEL_NOD: f32 = 0.055;

/// Side of the training square in eye-to-mouth distances, the median over WIDER boxes.
const SIDE_PER_AXIS: f32 = 2.75;

/// How far the head center lies above the eye-mouth midpoint, in eye-to-mouth distances.
const CENTER_UP: f32 = 0.15;

/// Quality attributes from the original WIDER FACE annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quality {
    /// Blur level: 0 clear, 1 normal, 2 heavy.
    pub blur: u8,
    /// Occlusion level: 0 none, 1 partial, 2 heavy.
    pub occlusion: u8,
    /// Whether the annotators marked the face as invalid.
    pub invalid: bool,
}

impl Quality {
    /// Whether the face is sharp and visible enough to learn from.
    #[must_use]
    pub fn is_good(self) -> bool {
        self.blur <= 1 && self.occlusion == 0 && !self.invalid
    }
}

/// One annotated face.
#[derive(Debug, Clone, Copy)]
pub struct Face {
    /// Quality attributes, if the original annotation was joined in.
    pub quality: Option<Quality>,
    /// Bounding box as `[x, y, width, height]` in image pixels.
    pub bbox: [f32; 4],
    /// The five landmarks as `[x, y]` pairs, if the face was annotated with them.
    pub landmarks: Option<[[f32; 2]; 5]>,
}

impl Face {
    /// The square the detector is trained to report, as `(center x, center y, side)`.
    ///
    /// WIDER boxes vary by about 17 percent in size relative to the facial
    /// features, which blurs every Haar feature. With landmarks, the square is
    /// therefore anchored on them: its side is the geometric mean of the box side
    /// and a multiple of the eye-to-mouth distance, and its center sits a fixed
    /// offset from the eye-mouth midpoint, shifted toward the back of the head as
    /// the face turns. Without landmarks it falls back to the box.
    #[must_use]
    pub fn square(&self) -> (f32, f32, f32) {
        let [x, y, w, h] = self.bbox;
        let box_side = w.max(h);

        let (Some((eyes, mouth, length)), Some(turn)) = (self.axis(), self.turn()) else {
            return (x + w / 2.0, y + h / 2.0, box_side * 1.05);
        };
        let center = midpoint(eyes, mouth);
        let along = [(mouth[0] - eyes[0]) / length, (mouth[1] - eyes[1]) / length];
        let across = [along[1], -along[0]];
        let back = -turn.signum() * (1.1 * turn.abs()).min(0.4);
        let side = 1.05 * (SIDE_PER_AXIS * length * box_side).sqrt();

        (
            center[0] + (back * across[0] - CENTER_UP * along[0]) * length,
            center[1] + (back * across[1] - CENTER_UP * along[1]) * length,
            side,
        )
    }

    /// Eye midpoint, mouth midpoint and the distance between them, if landmarks exist.
    fn axis(&self) -> Option<([f32; 2], [f32; 2], f32)> {
        let marks = self.landmarks?;
        let eyes = midpoint(marks[0], marks[1]);
        let mouth = midpoint(marks[3], marks[4]);
        let length = (mouth[0] - eyes[0]).hypot(mouth[1] - eyes[1]);

        (length > 1.0).then_some((eyes, mouth, length))
    }

    /// Distance between the eye midpoint and the mouth midpoint in pixels, if landmarks exist.
    ///
    /// Unlike the distance between the eyes, it barely changes when the head turns.
    #[must_use]
    pub fn eye_mouth_distance(&self) -> Option<f32> {
        self.axis().map(|(_, _, length)| length)
    }

    /// In-plane rotation in degrees, zero for an upright head, if landmarks exist.
    #[must_use]
    pub fn roll_deg(&self) -> Option<f32> {
        let (eyes, mouth, _) = self.axis()?;

        Some((mouth[0] - eyes[0]).atan2(mouth[1] - eyes[1]).to_degrees())
    }

    /// Approximate pitch in degrees, positive when looking up, if landmarks exist.
    ///
    /// Looking up moves the nose toward the eyes, looking down toward the mouth. An
    /// open mouth looks a little like looking up, so single labels are noisy.
    #[must_use]
    pub fn pitch_deg(&self) -> Option<f32> {
        let (eyes, mouth, length) = self.axis()?;
        let nose = self.landmarks?[2];
        let center = midpoint(eyes, mouth);
        let along = [(mouth[0] - eyes[0]) / length, (mouth[1] - eyes[1]) / length];
        let nod = ((nose[0] - center[0]) * along[0] + (nose[1] - center[1]) * along[1]) / length;

        Some(((LEVEL_NOD - nod) * DEGREES_PER_NOD).clamp(-60.0, 60.0))
    }

    /// Pose proxy: sideways offset of the nose from the eye-mouth axis, in axis lengths.
    ///
    /// Zero for a frontal face, about +0.3 for a half profile facing image-right
    /// and beyond +0.45 for a full profile. Negative values face image-left.
    #[must_use]
    pub fn turn(&self) -> Option<f32> {
        let (eyes, mouth, length) = self.axis()?;
        let nose = self.landmarks?[2];
        let center = midpoint(eyes, mouth);
        let across = [
            (mouth[1] - eyes[1]) / length,
            -(mouth[0] - eyes[0]) / length,
        ];

        Some(((nose[0] - center[0]) * across[0] + (nose[1] - center[1]) * across[1]) / length)
    }

    /// Approximate yaw in degrees derived from [`Face::turn`], clamped to +-90.
    #[must_use]
    pub fn yaw_deg(&self) -> Option<f32> {
        self.turn()
            .map(|turn| (turn * DEGREES_PER_TURN).clamp(-90.0, 90.0))
    }
}

/// Midpoint of two points.
fn midpoint(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [f32::midpoint(a[0], b[0]), f32::midpoint(a[1], b[1])]
}

/// All annotated faces of one image.
#[derive(Debug, Clone)]
pub struct Labels {
    /// Image path relative to the WIDER `images` directory.
    pub path: String,
    /// Every face in the image, with or without landmarks.
    pub faces: Vec<Face>,
}

/// Reads a `label.txt` file.
///
/// # Errors
///
/// Fails if the file cannot be read or a face line has fewer than four numbers.
pub fn read_labels(path: &Path) -> anyhow::Result<Vec<Labels>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut images: Vec<Labels> = Vec::new();

    for line in text.lines() {
        if let Some(name) = line.strip_prefix('#') {
            images.push(Labels {
                path: name.trim().to_owned(),
                faces: Vec::new(),
            });
        } else if let Some(current) = images.last_mut() {
            current.faces.push(parse_face(line)?);
        }
    }

    Ok(images)
}

/// Joins the quality attributes of the original WIDER annotation into `labels`.
///
/// `path` is a `wider_face_*_bbx_gt.txt` file. Faces are matched by image name and
/// exact box; faces without a match keep `quality: None`.
///
/// # Errors
///
/// Fails if the file cannot be read.
pub fn join_quality(labels: &mut [Labels], path: &Path) -> anyhow::Result<()> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut qualities = std::collections::HashMap::new();
    let mut image = "";

    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();

        if fields.len() >= 10 {
            let number = |i: usize| fields[i].parse::<u32>().unwrap_or(0);
            let quality = Quality {
                blur: number(4) as u8,
                occlusion: number(8) as u8,
                invalid: number(7) != 0,
            };
            qualities.insert(
                (image, [number(0), number(1), number(2), number(3)]),
                quality,
            );
        } else if line.contains('/') {
            image = line.trim();
        }
    }

    for label in labels.iter_mut() {
        for face in &mut label.faces {
            let key = (label.path.as_str(), face.bbox.map(|v| v as u32));
            face.quality = qualities.get(&key).copied();
        }
    }

    Ok(())
}

/// Parses one face line.
fn parse_face(line: &str) -> anyhow::Result<Face> {
    let numbers: Vec<f32> = line
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()
        .with_context(|| format!("bad face line: {line}"))?;
    anyhow::ensure!(numbers.len() >= 4, "face line too short: {line}");

    let bbox = [numbers[0], numbers[1], numbers[2], numbers[3]];
    let landmarks = (numbers.len() >= 19 && numbers[4] >= 0.0)
        .then(|| core::array::from_fn(|i| [numbers[4 + 3 * i], numbers[5 + 3 * i]]));

    Ok(Face {
        quality: None,
        bbox,
        landmarks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frontal upright face has no roll and no turn; moving the nose right turns it right.
    #[test]
    fn pose_proxy() {
        let line = "0 0 100 100 30 40 0 70 40 0 50 60 0 35 80 0 65 80 0 0.9";
        let frontal = parse_face(line).unwrap();
        let turned = parse_face(&line.replace("50 60", "62 60")).unwrap();

        assert!(frontal.roll_deg().unwrap().abs() < 1e-3);
        assert!(frontal.turn().unwrap().abs() < 1e-3);
        assert!((turned.turn().unwrap() - 0.3).abs() < 1e-3);
        assert!(frontal.pitch_deg().unwrap() > 0.0);
        let down = parse_face(&line.replace("50 60", "50 70")).unwrap();
        assert!(down.pitch_deg().unwrap() < -15.0);
        assert!(turned.square().0 < frontal.square().0);
        assert!(
            parse_face("1 2 3 4 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 0")
                .unwrap()
                .landmarks
                .is_none()
        );
    }
}
