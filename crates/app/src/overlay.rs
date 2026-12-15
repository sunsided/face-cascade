//! Drawing of the video frame and the detection overlays.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, Vec2};
use facecascade::eyes::Eyes;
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

/// Draws one tracked face: its box, a pointer showing the yaw and a caption.
///
/// The pointer starts at the box center and extends toward the side the face is
/// turned to, reaching the box edge at 90 degrees. Faces coasting on prediction
/// alone (no detection in this frame) are drawn thinner. The caption also shows
/// the in-plane rotation when `roll_deg` is known.
pub fn draw_face(
    painter: &egui::Painter,
    viewport: &Viewport,
    face: &TrackedFace,
    roll_deg: Option<f32>,
) {
    let color = confidence_color(face.confidence);
    let width = if face.misses == 0 { 3.0 } else { 1.0 };
    let min = viewport.to_screen(face.x, face.y);
    let rect = Rect::from_min_size(min, Vec2::splat(face.size * viewport.scale));

    painter.rect_stroke(rect, 4.0, Stroke::new(width, color), StrokeKind::Inside);

    let reach = face.yaw_deg.to_radians().sin() * rect.width() / 2.0;
    let tip = rect.center() + Vec2::new(reach, 0.0);
    painter.line_segment([rect.center(), tip], Stroke::new(3.0, Color32::WHITE));
    painter.circle_filled(tip, 5.0, Color32::WHITE);

    let roll = roll_deg.map_or_else(String::new, |roll| format!("  roll {roll:+.0}°"));
    let caption = format!(
        "#{}  {:.0}%  yaw {:+.0}°{roll}  {:?}",
        face.id,
        face.confidence * 100.0,
        face.yaw_deg,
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

/// Marks the located eyes with rings whose opacity follows their confidence.
pub fn draw_eyes(painter: &egui::Painter, viewport: &Viewport, eyes: &Eyes) {
    for eye in eyes.left.iter().chain(&eyes.right) {
        let alpha = (80.0 + 175.0 * eye.confidence.clamp(0.0, 1.0)) as u8;
        let color = Color32::from_rgba_unmultiplied(80, 200, 255, alpha);

        painter.circle_stroke(
            viewport.to_screen(eye.x, eye.y),
            6.0,
            Stroke::new(2.0, color),
        );
    }
}
