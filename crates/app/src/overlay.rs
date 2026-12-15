//! Drawing of the video frame and the detection overlays.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Shape, Stroke, Vec2, emath::Rot2};
use facecascade::eyes::Eyes;
use facecascade::pose::NOSE;
use facecascade::track::TrackedFace;

/// Maps image pixels to screen points for a frame shown inside a panel.
#[derive(Debug, Clone, Copy)]
pub struct Viewport {
    /// Screen rectangle the frame is drawn into.
    pub rect: Rect,
    /// Screen points per image pixel.
    pub scale: f32,
}

impl Viewport {
    /// Fits a frame of `size` pixels into `available`, centered, keeping its aspect ratio.
    pub fn fit(available: Rect, size: Vec2) -> Self {
        let scale = (available.width() / size.x).min(available.height() / size.y);
        let rect = Rect::from_center_size(available.center(), size * scale);

        Self { rect, scale }
    }

    /// Screen position of an image pixel coordinate.
    pub fn to_screen(self, x: f32, y: f32) -> Pos2 {
        self.rect.min + Vec2::new(x, y) * self.scale
    }
}

/// Color for a confidence: red when doubtful, yellow in between, green when sure.
fn confidence_color(confidence: f32) -> Color32 {
    let t = confidence.clamp(0.0, 1.0);
    let red = (510.0 * (1.0 - t)).min(255.0) as u8;
    let green = (510.0 * t).min(255.0) as u8;

    Color32::from_rgb(red, green, 60)
}

/// Draws one tracked face: its box tilted with the head, a pointer along the nose and a caption.
///
/// The pointer is the facing direction projected onto the image. It starts at the box
/// nose tip, or the box center if unknown, and is half a box long at 90 degrees. Faces coasting on prediction alone
/// (no detection in this frame) are drawn thinner.
pub fn draw_face(painter: &egui::Painter, viewport: &Viewport, face: &TrackedFace) {
    let color = confidence_color(face.confidence);
    let width = if face.misses == 0 { 3.0 } else { 1.0 };
    let min = viewport.to_screen(face.x, face.y);
    let rect = Rect::from_min_size(min, Vec2::splat(face.size * viewport.scale));
    let tilt = Rot2::from_angle(face.roll_deg.to_radians());
    let on_screen = |point: Pos2| rect.center() + tilt * (point - rect.center());
    let corners = [
        rect.left_top(),
        rect.right_top(),
        rect.right_bottom(),
        rect.left_bottom(),
    ];

    painter.add(Shape::closed_line(
        corners.map(on_screen).to_vec(),
        Stroke::new(width, color),
    ));

    let yaw = face.yaw_deg.to_radians();
    let pitch = face.pitch_deg.unwrap_or_default().to_radians();
    let facing = Vec2::new(yaw.sin() * pitch.cos(), -pitch.sin()) * rect.width() / 2.0;
    let nose = face.landmarks.map_or(rect.center(), |landmarks| {
        viewport.to_screen(landmarks[NOSE].0, landmarks[NOSE].1)
    });
    let tip = nose + tilt * facing;
    painter.line_segment([nose, tip], Stroke::new(3.0, Color32::WHITE));
    painter.circle_filled(tip, 5.0, Color32::WHITE);

    let pitch = face
        .pitch_deg
        .map_or_else(String::new, |pitch| format!("  pitch {pitch:+.0}°"));
    let caption = format!(
        "#{}  {:.0}%  yaw {:+.0}°{pitch}  roll {:+.0}°  {:?}",
        face.id,
        face.confidence * 100.0,
        face.yaw_deg,
        face.roll_deg,
        face.view
    );
    let anchor = rect.left_top() - Vec2::new(0.0, 4.0);
    let galley = painter.layout_no_wrap(caption, FontId::proportional(15.0), Color32::WHITE);
    let background = Align2::LEFT_BOTTOM
        .anchor_size(anchor, galley.size())
        .expand(3.0);

    painter.rect_filled(background, 3.0, Color32::from_black_alpha(170));
    painter.galley(background.min + Vec2::splat(3.0), galley, Color32::WHITE);
}

/// Marks the eyes with rings whose opacity follows the eye locator's confidence.
///
/// The rings sit on the face's smoothed landmarks where available; the located
/// positions themselves are not filtered over time.
pub fn draw_eyes(painter: &egui::Painter, viewport: &Viewport, face: &TrackedFace, eyes: &Eyes) {
    for (index, eye) in [eyes.left, eyes.right].into_iter().enumerate() {
        let Some(eye) = eye else {
            continue;
        };
        let (x, y) = face.landmarks.map_or((eye.x, eye.y), |marks| marks[index]);
        let alpha = (80.0 + 175.0 * eye.confidence.clamp(0.0, 1.0)) as u8;
        let color = Color32::from_rgba_unmultiplied(80, 200, 255, alpha);

        painter.circle_stroke(viewport.to_screen(x, y), 6.0, Stroke::new(2.0, color));
    }
}
