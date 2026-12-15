//! Browser camera capture through `getUserMedia`, a hidden video and a canvas.

use std::cell::RefCell;
use std::rc::Rc;

use eframe::egui;
use eframe::wasm_bindgen::{JsCast as _, JsValue};
use wasm_bindgen_futures::{JsFuture, spawn_local};
use web_sys::{
    CanvasRenderingContext2d, HtmlCanvasElement, HtmlVideoElement, MediaDeviceInfo,
    MediaDeviceKind, MediaDevices, MediaStream, MediaStreamConstraints, MediaStreamTrack,
    MediaTrackConstraints,
};

use super::{Device, Frame};

/// Frames wider than this are scaled down while being read back, to keep the page responsive.
const MAX_WIDTH: u32 = 960;

/// State filled in by asynchronous browser callbacks.
#[derive(Default)]
struct Shared {
    /// Cameras reported by the browser.
    devices: Vec<Device>,
    /// The most recent error.
    error: Option<String>,
    /// The running stream, kept to stop its tracks later.
    stream: Option<MediaStream>,
}

/// Lists cameras and captures from one of them.
pub struct Cameras {
    /// Used to repaint when asynchronous work finishes.
    ctx: egui::Context,
    /// Results of asynchronous browser calls.
    shared: Rc<RefCell<Shared>>,
    /// Device list as of the last call to [`Cameras::devices`].
    devices: Vec<Device>,
    /// The hidden video element playing the camera stream.
    video: Option<HtmlVideoElement>,
    /// Canvas used to read pixels back from the video.
    canvas: Option<(HtmlCanvasElement, CanvasRenderingContext2d)>,
    /// Playback time of the last frame handed out, to skip duplicates.
    last_time: f64,
}

impl Cameras {
    /// Creates the camera list; `ctx` is repainted when devices or frames arrive.
    pub fn new(ctx: &egui::Context) -> Self {
        let mut cameras = Self {
            ctx: ctx.clone(),
            shared: Rc::default(),
            devices: Vec::new(),
            video: None,
            canvas: None,
            last_time: -1.0,
        };
        cameras.refresh();

        cameras
    }

    /// Asks the browser for its cameras again. Names appear once camera access was granted.
    pub fn refresh(&mut self) {
        let (shared, ctx) = (Rc::clone(&self.shared), self.ctx.clone());

        spawn_local(async move {
            match list_devices().await {
                Ok(devices) => shared.borrow_mut().devices = devices,
                Err(error) => shared.borrow_mut().error = Some(describe(&error)),
            }

            ctx.request_repaint();
        });
    }

    /// The cameras reported by the browser so far.
    pub fn devices(&mut self) -> &[Device] {
        self.devices.clone_from(&self.shared.borrow().devices);

        &self.devices
    }

    /// Whether a camera is currently capturing.
    pub fn is_open(&self) -> bool {
        self.video.is_some()
    }

    /// Starts capturing from the camera with the given identifier; empty picks the default camera.
    pub fn open(&mut self, id: &str) {
        self.close();
        self.shared.borrow_mut().error = None;

        let Some(video) = create_video() else {
            self.shared.borrow_mut().error = Some("cannot create a video element".to_owned());
            return;
        };
        self.video = Some(video.clone());
        self.last_time = -1.0;

        let (shared, ctx, id) = (Rc::clone(&self.shared), self.ctx.clone(), id.to_owned());

        spawn_local(async move {
            match start_stream(&video, &id).await {
                Ok(stream) => {
                    shared.borrow_mut().stream = Some(stream);

                    // With permission granted, the browser now reveals the camera names.
                    if let Ok(devices) = list_devices().await {
                        shared.borrow_mut().devices = devices;
                    }
                }
                Err(error) => shared.borrow_mut().error = Some(describe(&error)),
            }

            ctx.request_repaint();
        });
    }

    /// Stops capturing and releases the camera.
    pub fn close(&mut self) {
        if let Some(stream) = self.shared.borrow_mut().stream.take() {
            for track in stream.get_tracks() {
                track.unchecked_into::<MediaStreamTrack>().stop();
            }
        }

        if let Some(video) = self.video.take() {
            video.set_src_object(None);
        }
    }

    /// Reads the current video frame, if it is new since the last call.
    pub fn poll(&mut self) -> Option<Frame> {
        let video = self.video.as_ref()?;

        // Keep the interface ticking while the camera runs; video frames do not wake egui.
        self.ctx.request_repaint();

        let ready = video.ready_state() >= 2 && video.video_width() > 0;

        // The playback clock only advances with a new frame, so an unchanged reading means a repeat.
        if !ready || video.current_time() <= self.last_time {
            return None;
        }

        self.last_time = video.current_time();

        let scale = (f64::from(MAX_WIDTH) / f64::from(video.video_width())).min(1.0);
        let width = (f64::from(video.video_width()) * scale) as u32;
        let height = (f64::from(video.video_height()) * scale) as u32;

        if self.canvas.is_none() {
            self.canvas = create_canvas();
        }

        let (canvas, context) = self.canvas.as_ref()?;

        if canvas.width() != width || canvas.height() != height {
            canvas.set_width(width);
            canvas.set_height(height);
        }

        context
            .draw_image_with_html_video_element_and_dw_and_dh(
                video,
                0.0,
                0.0,
                f64::from(width),
                f64::from(height),
            )
            .ok()?;
        let pixels = context
            .get_image_data(0.0, 0.0, f64::from(width), f64::from(height))
            .ok()?;

        Some(Frame {
            width: width as usize,
            height: height as usize,
            rgba: pixels.data().0,
        })
    }

    /// The most recent camera error.
    pub fn error(&self) -> Option<String> {
        self.shared.borrow().error.clone()
    }
}

/// The browser's media device interface.
fn media_devices() -> Result<MediaDevices, JsValue> {
    web_sys::window()
        .ok_or_else(|| JsValue::from_str("no window"))?
        .navigator()
        .media_devices()
}

/// Lists the video inputs known to the browser.
async fn list_devices() -> Result<Vec<Device>, JsValue> {
    let infos = JsFuture::from(media_devices()?.enumerate_devices()?).await?;
    let devices = js_sys::Array::from(&infos)
        .iter()
        .map(JsValue::unchecked_into::<MediaDeviceInfo>)
        .filter(|info| info.kind() == MediaDeviceKind::Videoinput)
        .enumerate()
        .map(|(index, info)| Device {
            id: info.device_id(),
            label: if info.label().is_empty() {
                format!("Camera {}", index + 1)
            } else {
                info.label()
            },
        })
        .collect();

    Ok(devices)
}

/// Requests the camera and starts playing it in `video`.
async fn start_stream(video: &HtmlVideoElement, id: &str) -> Result<MediaStream, JsValue> {
    let constraints = MediaStreamConstraints::new();

    if id.is_empty() {
        constraints.set_video(&JsValue::TRUE);
    } else {
        let exact = js_sys::Object::new();
        js_sys::Reflect::set(&exact, &"exact".into(), &id.into())?;

        let track = MediaTrackConstraints::new();
        track.set_device_id(&exact);
        constraints.set_video(&track);
    }

    let stream: MediaStream =
        JsFuture::from(media_devices()?.get_user_media_with_constraints(&constraints)?)
            .await?
            .unchecked_into();
    video.set_src_object(Some(&stream));
    JsFuture::from(video.play()?).await?;

    Ok(stream)
}

/// Creates a detached, muted video element that may play inline on phones.
fn create_video() -> Option<HtmlVideoElement> {
    let video: HtmlVideoElement = web_sys::window()?
        .document()?
        .create_element("video")
        .ok()?
        .dyn_into()
        .ok()?;
    video.set_muted(true);
    video.set_autoplay(true);
    video.set_attribute("playsinline", "").ok()?;

    Some(video)
}

/// Creates a detached canvas with a 2D context tuned for frequent read-back.
fn create_canvas() -> Option<(HtmlCanvasElement, CanvasRenderingContext2d)> {
    let canvas: HtmlCanvasElement = web_sys::window()?
        .document()?
        .create_element("canvas")
        .ok()?
        .dyn_into()
        .ok()?;
    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"willReadFrequently".into(), &JsValue::TRUE).ok()?;
    let context = canvas
        .get_context_with_context_options("2d", &options)
        .ok()??
        .dyn_into()
        .ok()?;

    Some((canvas, context))
}

/// Turns a JavaScript error into a message for the user.
fn describe(error: &JsValue) -> String {
    let text = js_sys::Reflect::get(error, &"message".into())
        .ok()
        .and_then(|message| message.as_string())
        .unwrap_or_else(|| format!("{error:?}"));

    format!("camera: {text}")
}
