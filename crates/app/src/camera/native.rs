//! Native camera capture through `nokhwa`, on a background thread.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;

use eframe::egui;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{ApiBackend, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType};

use super::{Device, Frame};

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
        #[cfg(target_os = "macos")]
        nokhwa::nokhwa_initialize(|_granted| {});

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
        match nokhwa::query(ApiBackend::Auto) {
            Ok(found) => {
                self.devices = found
                    .iter()
                    .map(|info| Device {
                        id: info.index().as_string(),
                        label: info.human_name(),
                    })
                    .collect();
            }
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

        let index = id
            .parse()
            .map_or_else(|_| CameraIndex::String(id.to_owned()), CameraIndex::Index);
        let stop = Arc::new(AtomicBool::new(false));
        let thread = std::thread::spawn({
            let (stop, shared, ctx) = (
                Arc::clone(&stop),
                Arc::clone(&self.shared),
                self.ctx.clone(),
            );
            move || capture_loop(&index, &stop, &shared, &ctx)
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
fn capture_loop(
    index: &CameraIndex,
    stop: &AtomicBool,
    shared: &Mutex<Shared>,
    ctx: &egui::Context,
) {
    let publish = |update: &dyn Fn(&mut Shared)| {
        update(&mut shared.lock().unwrap_or_else(PoisonError::into_inner));
        ctx.request_repaint();
    };
    let format = RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
    let mut camera = match nokhwa::Camera::new(index.clone(), format).and_then(|mut camera| {
        camera.open_stream()?;
        Ok(camera)
    }) {
        Ok(camera) => camera,
        Err(error) => {
            publish(&|shared| shared.error = Some(format!("cannot open camera: {error}")));
            return;
        }
    };

    while !stop.load(Ordering::Relaxed) {
        let frame = camera
            .frame()
            .map_err(|error| error.to_string())
            .and_then(|buffer| {
                let resolution = buffer.resolution();
                decode(
                    buffer.buffer(),
                    buffer.source_frame_format(),
                    resolution.width() as usize,
                    resolution.height() as usize,
                )
            });

        match frame {
            Ok(frame) => publish(&|shared| shared.frame = Some(frame.clone())),
            Err(error) => {
                publish(&|shared| shared.error = Some(format!("camera stopped: {error}")));
                break;
            }
        }
    }

    // The stream ends with the camera; a failure to stop it cleanly changes nothing for the user.
    camera.stop_stream().ok();
}

/// Converts a raw camera buffer to RGBA.
fn decode(bytes: &[u8], format: FrameFormat, width: usize, height: usize) -> Result<Frame, String> {
    let rgba = match format {
        FrameFormat::MJPEG => {
            let picture = image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg)
                .map_err(|error| error.to_string())?
                .to_rgba8();
            let (width, height) = (picture.width() as usize, picture.height() as usize);

            return Ok(Frame {
                width,
                height,
                rgba: picture.into_raw(),
            });
        }
        FrameFormat::YUYV => yuyv_to_rgba(bytes),
        FrameFormat::RAWRGB => bytes
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[r, g, b]| [r, g, b, 255])
            .collect(),
        FrameFormat::RAWBGR => bytes
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[b, g, r]| [r, g, b, 255])
            .collect(),
        FrameFormat::GRAY => bytes.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        FrameFormat::NV12 => nv12_to_rgba(bytes, width, height),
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
