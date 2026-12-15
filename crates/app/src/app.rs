//! Application state and user interface.

use std::sync::{Arc, Mutex, PoisonError};

use eframe::egui::{self, Color32, TextureHandle, TextureOptions, Vec2};
use facecascade::eyes::{EyeFinder, Eyes};
use facecascade::pose::PoseEstimator;
use facecascade::track::{TrackedFace, Tracker};
use facecascade::{Detection, Detector, GrayImage, Model, Params, View};

use crate::camera::{Cameras, Frame};
use crate::clock::now_ms;
use crate::overlay::{Viewport, draw_eyes, draw_face};

/// The trained model shipped with the app.
const MODEL: &[u8] = include_bytes!("../../../models/default.fcm");

/// The eye locator shipped with the app.
const EYE_MODEL: &[u8] = include_bytes!("../../../models/eyes.fcm");

/// The head pose estimator shipped with the app.
const POSE_MODEL: &[u8] = include_bytes!("../../../models/pose.fcm");

/// Weight of the newest sample in the smoothed timing figures.
const TIMING_SMOOTHING: f64 = 0.1;

/// Bytes of a dropped file, or the reason it could not be read.
type FileContents = Result<Vec<u8>, String>;

/// Smoothed performance figures shown in the side panel.
#[derive(Debug, Default)]
struct Stats {
    /// Detection time per frame in milliseconds.
    detect_ms: f64,
    /// Processed camera frames per second.
    fps: f64,
    /// Clock reading at the previous processed frame, in milliseconds.
    last_frame_ms: Option<f64>,
    /// Whether the last frame was searched completely rather than around tracks only.
    full_scan: bool,
}

impl Stats {
    /// Records the time of a new frame and returns the seconds since the previous one.
    fn tick(&mut self) -> f32 {
        let now = now_ms();
        let elapsed_ms = self
            .last_frame_ms
            .map_or(33.0, |last| (now - last).max(1.0));
        self.last_frame_ms = Some(now);
        self.fps += TIMING_SMOOTHING * (1000.0 / elapsed_ms - self.fps);

        (elapsed_ms / 1000.0) as f32
    }

    /// Records how long detection took.
    fn record_detect(&mut self, milliseconds: f64) {
        self.detect_ms += TIMING_SMOOTHING * (milliseconds - self.detect_ms);
    }
}

/// Optional steps of the detection pipeline, toggled in the side panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Steps {
    /// Whether to track faces between frames instead of scanning every frame fully.
    tracking: bool,
    /// Whether to look for eyes and weigh each face's confidence by them.
    eye_check: bool,
}

/// The demo application.
pub struct App {
    /// The face detector with the bundled model.
    detector: Detector,
    /// Follows faces between frames.
    tracker: Tracker,
    /// Detection settings edited in the side panel.
    params: Params,
    /// Camera list and capture.
    cameras: Cameras,
    /// Identifier of the camera chosen in the combo box; empty for the default camera.
    selected: String,
    /// Camera frames wider than this are shrunk before anything else happens to them.
    max_width: usize,
    /// Whether to flip camera frames for a mirror-like preview.
    mirror: bool,
    /// Which optional detection steps are switched on.
    steps: Steps,
    /// The frame on screen, kept to redo detection on a still image when settings change.
    frame: Frame,
    /// Whether the frame on screen is a dropped still image rather than live video.
    still: bool,
    /// GPU texture of the frame on screen.
    texture: Option<TextureHandle>,
    /// Finds the eyes inside each face.
    eye_finder: EyeFinder,
    /// Measures faces found without the tracker, which has its own copy.
    pose_estimator: PoseEstimator,
    /// Yaw and pitch in degrees measured while the user looked straight at the camera.
    ///
    /// Every face is measured with an offset of its own, which is subtracted for display.
    straight: (f32, f32),
    /// Faces below this confidence (after weighing, if enabled) are not drawn.
    min_shown: f32,
    /// Faces found in the frame on screen, each with its eyes.
    faces: Vec<(TrackedFace, Eyes)>,
    /// Performance figures.
    stats: Stats,
    /// Contents of the most recently dropped file, or why it could not be read, until processed.
    dropped: Arc<Mutex<Option<FileContents>>>,
    /// Problem with a dropped file, shown in the side panel.
    file_error: Option<String>,
}

impl App {
    /// Creates the app and lists the cameras.
    ///
    /// # Panics
    ///
    /// Panics if a bundled model is corrupt, which would be a build error.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let model = Model::from_bytes(MODEL).expect("the bundled model is valid");
        let eye_model = Model::from_bytes(EYE_MODEL).expect("the bundled eye model is valid");
        let pose_estimator =
            PoseEstimator::from_bytes(POSE_MODEL).expect("the bundled pose model is valid");

        Self {
            detector: Detector::new(model),
            tracker: Tracker::default().with_estimator(pose_estimator.clone()),
            params: Params {
                min_size: 64.0,
                ..Params::default()
            },
            cameras: Cameras::new(&cc.egui_ctx),
            selected: String::new(),
            max_width: 960,
            mirror: true,
            steps: Steps {
                tracking: true,
                eye_check: true,
            },
            frame: Frame::default(),
            still: false,
            texture: None,
            eye_finder: EyeFinder::new(eye_model),
            pose_estimator,
            straight: (0.0, 0.0),
            min_shown: 0.3,
            faces: Vec::new(),
            stats: Stats::default(),
            dropped: Arc::default(),
            file_error: None,
        }
    }

    /// Takes in a new camera frame, if one is ready, and searches it for faces.
    fn process_camera(&mut self, ctx: &egui::Context) {
        let Some(mut frame) = self.cameras.poll() else {
            return;
        };

        frame.shrink_to(self.max_width);

        if self.mirror {
            frame.mirror();
        }

        let dt = self.stats.tick();
        self.still = false;
        self.show_frame(ctx, frame);
        self.detect(dt);
    }

    /// Starts reading files dropped onto the window; the newest one wins.
    fn read_dropped_files(&mut self, ctx: &egui::Context) {
        for file in ctx.input(|input| input.raw.dropped_files.clone()) {
            let slot = Arc::clone(&self.dropped);

            #[cfg(not(target_arch = "wasm32"))]
            {
                *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(file.bytes());
            }

            // Browsers only hand out file contents asynchronously.
            #[cfg(target_arch = "wasm32")]
            {
                let ctx = ctx.clone();

                wasm_bindgen_futures::spawn_local(async move {
                    let bytes = file.bytes_async().await;
                    *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(bytes);
                    ctx.request_repaint();
                });
            }
        }
    }

    /// Shows a dropped image once its bytes have arrived, replacing the live video.
    fn process_dropped_file(&mut self, ctx: &egui::Context) {
        let Some(bytes) = self
            .dropped
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        else {
            return;
        };
        let decoded = bytes
            .and_then(|bytes| image::load_from_memory(&bytes).map_err(|error| error.to_string()));

        match decoded {
            Ok(picture) => {
                let picture = picture.to_rgba8();
                let frame = Frame {
                    width: picture.width() as usize,
                    height: picture.height() as usize,
                    rgba: picture.into_raw(),
                };
                self.cameras.close();
                self.file_error = None;
                self.still = true;
                self.show_frame(ctx, frame);
                self.detect_still();
            }
            Err(error) => self.file_error = Some(format!("cannot open image: {error}")),
        }
    }

    /// Makes `frame` the frame on screen.
    fn show_frame(&mut self, ctx: &egui::Context, frame: Frame) {
        let picture =
            egui::ColorImage::from_rgba_unmultiplied([frame.width, frame.height], &frame.rgba);

        match &mut self.texture {
            Some(texture) => texture.set(picture, TextureOptions::LINEAR),
            None => self.texture = Some(ctx.load_texture("frame", picture, TextureOptions::LINEAR)),
        }

        self.frame = frame;
    }

    /// The frame on screen as a gray image, or `None` before the first frame.
    fn gray(&self) -> Option<GrayImage> {
        GrayImage::from_rgba(self.frame.width, self.frame.height, &self.frame.rgba)
            .ok()
            .filter(|gray| gray.width() > 0)
    }

    /// Searches the live frame on screen, with or without tracking.
    fn detect(&mut self, dt: f32) {
        let Some(gray) = self.gray() else {
            return;
        };
        let start = now_ms();

        let faces = if self.steps.tracking {
            let faces = self
                .tracker
                .step(&mut self.detector, &gray, &self.params, dt);
            self.stats.full_scan = self.tracker.scanned_fully();
            faces
        } else {
            let detections = self.detector.detect(&gray, &self.params);
            self.stats.full_scan = true;
            detections
                .iter()
                .zip(0..)
                .map(|(d, id)| untracked(d, &self.pose_estimator, &gray, id))
                .collect()
        };

        self.faces = faces
            .into_iter()
            .map(|face| self.check_eyes(&gray, face))
            .collect();
        self.stats.record_detect(now_ms() - start);
    }

    /// Looks for the eyes of a face and, if enabled, weighs its confidence by them.
    ///
    /// Faces that were only predicted in this frame are not searched.
    fn check_eyes(&mut self, gray: &GrayImage, mut face: TrackedFace) -> (TrackedFace, Eyes) {
        if !self.steps.eye_check || face.misses > 0 {
            return (face, Eyes::default());
        }

        let eyes = self
            .eye_finder
            .find(gray, (face.x, face.y, face.size), face.roll_deg);

        face.confidence = eyes.weigh(face.confidence, face.yaw_deg);

        (face, eyes)
    }

    /// Searches the still image on screen from scratch.
    fn detect_still(&mut self) {
        let tracking = std::mem::replace(&mut self.steps.tracking, false);
        self.tracker.reset();
        self.detect(0.0);
        self.steps.tracking = tracking;
    }

    /// The side panel: camera choice, detection settings and figures.
    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Camera");
        self.camera_controls(ui);
        ui.separator();

        ui.heading("Detection");
        let before = (self.params, self.steps);
        ui.add(
            egui::Slider::new(&mut self.params.min_size, 24.0..=400.0)
                .text("min face (px)")
                .logarithmic(true),
        );
        ui.add(
            egui::Slider::new(&mut self.params.min_confidence, 0.0..=0.99).text("min confidence"),
        );
        ui.add(egui::Slider::new(&mut self.params.min_neighbors, 1..=8).text("min neighbors"));
        ui.add(egui::Slider::new(&mut self.params.scale_factor, 1.05..=1.5).text("scale step"));
        ui.add(egui::Slider::new(&mut self.params.step, 1..=4).text("window step"));
        ui.checkbox(&mut self.steps.tracking, "track between frames (Kalman)");
        ui.checkbox(&mut self.steps.eye_check, "weigh confidence by eyes");
        ui.add(egui::Slider::new(&mut self.min_shown, 0.0..=0.99).text("min shown confidence"));

        self.straight_controls(ui);

        if self.still && before != (self.params, self.steps) {
            self.detect_still();
        }

        ui.separator();
        self.figures(ui);
        ui.separator();
        ui.label("Drop an image file onto the window to try a still picture.");

        for message in self.cameras.error().iter().chain(&self.file_error) {
            ui.colored_label(Color32::LIGHT_RED, message);
        }
    }

    /// Buttons that make the current head pose of the most confident face the straight one.
    fn straight_controls(&mut self, ui: &mut egui::Ui) {
        let current = self
            .shown()
            .max_by(|(a, _), (b, _)| a.confidence.total_cmp(&b.confidence))
            .map(|(face, _)| (face.yaw_deg, face.pitch_deg.unwrap_or_default()));

        ui.horizontal(|ui| {
            let set = ui
                .add_enabled(
                    current.is_some(),
                    egui::Button::new("I am looking straight"),
                )
                .on_hover_text("Look at the camera and click to zero yaw and pitch for your face.");

            if let Some(pose) = current.filter(|_| set.clicked()) {
                self.straight = pose;
            }

            if ui.button("Reset").clicked() {
                self.straight = (0.0, 0.0);
            }
        });
    }

    /// Camera combo box and start/stop buttons.
    fn camera_controls(&mut self, ui: &mut egui::Ui) {
        let devices = self.cameras.devices().to_vec();
        let current = devices
            .iter()
            .find(|device| device.id == self.selected)
            .map_or("Default camera", |device| device.label.as_str());

        egui::ComboBox::from_id_salt("camera")
            .width(210.0)
            .selected_text(current)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.selected, String::new(), "Default camera");

                for device in &devices {
                    ui.selectable_value(&mut self.selected, device.id.clone(), &device.label);
                }
            });

        ui.horizontal(|ui| {
            if self.cameras.is_open() {
                if ui.button("Stop").clicked() {
                    self.cameras.close();
                }
            } else if ui.button("Start").clicked() {
                self.tracker.reset();
                self.cameras.open(&self.default_or_selected(&devices));
            }

            if ui.button("Refresh list").clicked() {
                self.cameras.refresh();
            }
        });
        ui.checkbox(&mut self.mirror, "mirror preview");
        ui.horizontal(|ui| {
            ui.label("working width");

            for width in [640, 960, 1280, 1920] {
                ui.selectable_value(&mut self.max_width, width, width.to_string());
            }

            ui.selectable_value(&mut self.max_width, usize::MAX, "full");
        });
    }

    /// The identifier to open: the selection, or the first listed camera where one is needed.
    fn default_or_selected(&self, devices: &[crate::camera::Device]) -> String {
        if !self.selected.is_empty() || cfg!(target_arch = "wasm32") {
            return self.selected.clone();
        }

        devices
            .first()
            .map_or_else(|| "0".to_owned(), |device| device.id.clone())
    }

    /// Timing and size figures.
    fn figures(&self, ui: &mut egui::Ui) {
        egui::Grid::new("figures").num_columns(2).show(ui, |ui| {
            ui.label("frame");
            ui.label(format!("{} x {}", self.frame.width, self.frame.height));
            ui.end_row();
            ui.label("detection");
            ui.label(format!("{:.1} ms", self.stats.detect_ms));
            ui.end_row();
            ui.label("frames/s");
            ui.label(format!("{:.0}", self.stats.fps));
            ui.end_row();
            ui.label("search");
            ui.label(if self.stats.full_scan {
                "full frame"
            } else {
                "around tracks"
            });
            ui.end_row();
            ui.label("faces");
            ui.label(self.shown().count().to_string());
            ui.end_row();
            ui.label("model");
            ui.label(format!("{} features", self.detector.model().weak_count()));
            ui.end_row();
        });
    }

    /// The central panel: the frame with the faces drawn over it.
    fn picture(&self, ui: &mut egui::Ui) {
        let Some(texture) = &self.texture else {
            ui.centered_and_justified(|ui| ui.label("Start a camera or drop an image here."));
            return;
        };
        let size = Vec2::new(self.frame.width as f32, self.frame.height as f32);
        let viewport = Viewport::fit(ui.available_rect_before_wrap(), size);
        let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        let painter = ui.painter_at(viewport.rect);

        painter.image(texture.id(), viewport.rect, uv, Color32::WHITE);

        for (face, eyes) in self.shown() {
            let yaw_deg = face.yaw_deg - self.straight.0;
            let face = TrackedFace {
                yaw_deg,
                pitch_deg: face.pitch_deg.map(|pitch| pitch - self.straight.1),
                view: View::from_yaw(yaw_deg),
                ..*face
            };
            draw_face(&painter, &viewport, &face);
            draw_eyes(&painter, &viewport, &face, eyes);
        }
    }

    /// The faces confident enough to be drawn.
    fn shown(&self) -> impl Iterator<Item = &(TrackedFace, Eyes)> {
        self.faces
            .iter()
            .filter(|(face, _)| face.confidence >= self.min_shown)
    }
}

/// Measures a plain detection and presents it as a tracked face, for display without tracking.
fn untracked(
    detection: &Detection,
    estimator: &PoseEstimator,
    gray: &GrayImage,
    id: u64,
) -> TrackedFace {
    let square = (detection.x, detection.y, detection.size);
    let shape = estimator.estimate(gray, square, detection.roll_deg);

    TrackedFace {
        id,
        x: shape.center.0 - shape.size / 2.0,
        y: shape.center.1 - shape.size / 2.0,
        size: shape.size,
        vx: 0.0,
        vy: 0.0,
        yaw_deg: shape.pose.yaw_deg,
        pitch_deg: Some(shape.pose.pitch_deg),
        roll_deg: shape.pose.roll_deg,
        landmarks: Some(shape.landmarks),
        view: View::from_yaw(shape.pose.yaw_deg),
        confidence: detection.confidence,
        misses: 0,
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.read_dropped_files(ctx);
        self.process_dropped_file(ctx);
        self.process_camera(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::left("controls")
            .default_size(260.0)
            .show(ui, |ui| self.controls(ui));
        egui::CentralPanel::default().show(ui, |ui| self.picture(ui));
    }
}
