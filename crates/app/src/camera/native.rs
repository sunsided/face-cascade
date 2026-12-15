//! Native camera capture on a background thread.
//!
//! The system specific part sits in a backend module with three items: `list`, and a
//! `Source` with `open` and `next_frame`. Linux talks to `Video4Linux` directly,
//! everything else goes through `nokhwa`.

#[cfg(not(target_os = "linux"))]
#[path = "native/nokhwa.rs"]
mod backend;
#[cfg(target_os = "linux")]
#[path = "native/v4l.rs"]
mod backend;
mod mjpeg;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;

use eframe::egui;

use super::{Device, Frame};

/// Pixel encodings [`decode`] understands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Encoding {
    /// A sequence of JPEG pictures.
    Mjpeg,
    /// Packed YUV 4:2:2 in the order Y, U, Y, V.
    Yuyv,
    /// Planar luma followed by interleaved chroma at half resolution.
    Nv12,
    /// One byte of luma per pixel, typical for infrared cameras.
    Gray,
    /// Packed red, green, blue.
    Rgb,
    /// Packed blue, green, red.
    Bgr,
}

/// State shared between the capture thread and the user interface.
#[derive(Default)]
struct Shared {
    /// The newest frame not yet taken by the user interface.
    frame: Option<Frame>,
    /// The most recent error, shown until the next successful start.
    error: Option<String>,
}

/// A running capture thread.
struct Capture {
    /// Set to ask the thread to stop.
    stop: Arc<AtomicBool>,
    /// Handle to join the thread on shutdown.
    thread: Option<JoinHandle<()>>,
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);

        if let Some(thread) = self.thread.take() {
            // A panicked capture thread has already reported its error; nothing to add.
            thread.join().ok();
        }
    }
}

/// Lists cameras and captures from one of them.
pub struct Cameras {
    /// Used to wake the user interface when a frame arrives.
    ctx: egui::Context,
    /// Cameras found by the last [`Cameras::refresh`].
    devices: Vec<Device>,
    /// Frame and error hand-over from the capture thread.
    shared: Arc<Mutex<Shared>>,
    /// The running capture, if any.
    capture: Option<Capture>,
}

impl Cameras {
    /// Creates the camera list; `ctx` is repainted whenever a frame arrives.
    pub fn new(ctx: &egui::Context) -> Self {
        let mut cameras = Self {
            ctx: ctx.clone(),
            devices: Vec::new(),
            shared: Arc::default(),
            capture: None,
        };
        cameras.refresh();

        cameras
    }

    /// Queries the system for cameras again.
    pub fn refresh(&mut self) {
        match backend::list() {
            Ok(devices) => self.devices = devices,
            Err(error) => self.set_error(format!("cannot list cameras: {error}")),
        }
    }

    /// The cameras found by the last refresh.
    pub fn devices(&self) -> &[Device] {
        &self.devices
    }

    /// Whether a camera is currently capturing.
    pub fn is_open(&self) -> bool {
        self.capture.is_some()
    }

    /// Starts capturing from the camera with the given identifier, replacing any running capture.
    pub fn open(&mut self, id: &str) {
        self.close();
        self.lock().error = None;

        let id = id.to_owned();
        let stop = Arc::new(AtomicBool::new(false));
        let thread = std::thread::spawn({
            let (stop, shared, ctx) = (
                Arc::clone(&stop),
                Arc::clone(&self.shared),
                self.ctx.clone(),
            );
            move || capture_loop(&id, &stop, &shared, &ctx)
        });

        self.capture = Some(Capture {
            stop,
            thread: Some(thread),
        });
    }

    /// Stops capturing.
    pub fn close(&mut self) {
        self.capture = None;
    }

    /// Takes the newest frame, if one arrived since the last call.
    pub fn poll(&mut self) -> Option<Frame> {
        self.lock().frame.take()
    }

    /// The most recent camera error.
    pub fn error(&self) -> Option<String> {
        self.lock().error.clone()
    }

    /// Records an error for display.
    fn set_error(&self, message: String) {
        self.lock().error = Some(message);
    }

    /// Locks the shared state; a poisoned lock still holds usable data.
    fn lock(&self) -> std::sync::MutexGuard<'_, Shared> {
        self.shared.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Body of the capture thread: opens the camera and publishes frames until told to stop.
fn capture_loop(id: &str, stop: &AtomicBool, shared: &Mutex<Shared>, ctx: &egui::Context) {
    let publish = |update: &dyn Fn(&mut Shared)| {
        update(&mut shared.lock().unwrap_or_else(PoisonError::into_inner));
        ctx.request_repaint();
    };
    let mut source = match backend::Source::open(id) {
        Ok(source) => source,
        Err(error) => {
            publish(&|shared| shared.error = Some(format!("cannot open camera: {error}")));
            return;
        }
    };

    while !stop.load(Ordering::Relaxed) {
        match source.next_frame() {
            Ok(frame) => publish(&|shared| shared.frame = Some(frame.clone())),
            Err(error) => {
                publish(&|shared| shared.error = Some(format!("camera stopped: {error}")));
                break;
            }
        }
    }
}

/// Converts a raw camera buffer to RGBA.
fn decode(bytes: &[u8], format: Encoding, width: usize, height: usize) -> Result<Frame, String> {
    let rgba = match format {
        Encoding::Mjpeg => {
            let picture = image::load_from_memory_with_format(
                &mjpeg::with_tables(bytes),
                image::ImageFormat::Jpeg,
            )
            .map_err(|error| error.to_string())?
            .to_rgba8();
            let (width, height) = (picture.width() as usize, picture.height() as usize);

            return Ok(Frame {
                width,
                height,
                rgba: picture.into_raw(),
            });
        }
        Encoding::Yuyv => yuyv_to_rgba(bytes),
        Encoding::Rgb => bytes
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[r, g, b]| [r, g, b, 255])
            .collect(),
        Encoding::Bgr => bytes
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[b, g, r]| [r, g, b, 255])
            .collect(),
        Encoding::Gray => bytes.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        Encoding::Nv12 => nv12_to_rgba(bytes, width, height),
    };

    if rgba.len() == width * height * 4 {
        Ok(Frame {
            width,
            height,
            rgba,
        })
    } else {
        Err(format!(
            "unexpected {format:?} buffer size for {width}x{height}"
        ))
    }
}

/// Converts one BT.601 YUV sample to RGBA.
fn yuv_to_rgba(y: u8, u: u8, v: u8) -> [u8; 4] {
    let (y, u, v) = (f32::from(y), f32::from(u) - 128.0, f32::from(v) - 128.0);
    let channel = |value: f32| value.clamp(0.0, 255.0) as u8;

    [
        channel(y + 1.402 * v),
        channel(y - 0.344 * u - 0.714 * v),
        channel(y + 1.772 * u),
        255,
    ]
}

/// Converts packed YUYV 4:2:2 to RGBA.
fn yuyv_to_rgba(bytes: &[u8]) -> Vec<u8> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[y0, u, y1, v]| [yuv_to_rgba(y0, u, v), yuv_to_rgba(y1, u, v)])
        .flatten()
        .collect()
}

/// Converts planar NV12 4:2:0 to RGBA; returns an empty buffer if `bytes` is too short.
fn nv12_to_rgba(bytes: &[u8], width: usize, height: usize) -> Vec<u8> {
    if bytes.len() < width * height * 3 / 2 {
        return Vec::new();
    }

    let (luma, chroma) = bytes.split_at(width * height);
    let mut rgba = Vec::with_capacity(width * height * 4);

    for y in 0..height {
        for x in 0..width {
            let pair = (y / 2) * width + (x / 2) * 2;
            rgba.extend_from_slice(&yuv_to_rgba(
                luma[y * width + x],
                chroma[pair],
                chroma[pair + 1],
            ));
        }
    }

    rgba
}
