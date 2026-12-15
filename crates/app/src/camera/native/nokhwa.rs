//! Camera backend for macOS and Windows on top of `nokhwa`.

use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{ApiBackend, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType};

use super::{Encoding, decode};
use crate::camera::{Device, Frame};

/// Lists the cameras of the system.
///
/// # Errors
///
/// Fails if the system's camera service cannot be queried.
pub fn list() -> Result<Vec<Device>, String> {
    #[cfg(target_os = "macos")]
    nokhwa::nokhwa_initialize(|_granted| {});

    let found = nokhwa::query(ApiBackend::Auto).map_err(|error| error.to_string())?;

    Ok(found
        .iter()
        .map(|info| Device {
            id: info.index().as_string(),
            label: info.human_name(),
        })
        .collect())
}

/// An open, streaming camera.
pub struct Source {
    /// The camera handle.
    camera: nokhwa::Camera,
}

impl Source {
    /// Opens the camera with the given [`Device::id`] at its highest frame rate.
    ///
    /// # Errors
    ///
    /// Fails if the camera is gone, in use or offers no usable format.
    pub fn open(id: &str) -> Result<Self, String> {
        let index = id
            .parse()
            .map_or_else(|_| CameraIndex::String(id.to_owned()), CameraIndex::Index);
        let format =
            RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
        let mut camera = nokhwa::Camera::new(index, format).map_err(|error| error.to_string())?;
        camera.open_stream().map_err(|error| error.to_string())?;

        Ok(Self { camera })
    }

    /// Waits for the next frame.
    ///
    /// # Errors
    ///
    /// Fails if the camera stops delivering or sends a broken picture.
    pub fn next_frame(&mut self) -> Result<Frame, String> {
        let buffer = self.camera.frame().map_err(|error| error.to_string())?;
        let resolution = buffer.resolution();
        let encoding = match buffer.source_frame_format() {
            FrameFormat::MJPEG => Encoding::Mjpeg,
            FrameFormat::YUYV => Encoding::Yuyv,
            FrameFormat::NV12 => Encoding::Nv12,
            FrameFormat::GRAY => Encoding::Gray,
            FrameFormat::RAWRGB => Encoding::Rgb,
            FrameFormat::RAWBGR => Encoding::Bgr,
        };

        decode(
            buffer.buffer(),
            encoding,
            resolution.width() as usize,
            resolution.height() as usize,
        )
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        // The stream ends with the camera; a failure to stop it cleanly changes nothing for the user.
        self.camera.stop_stream().ok();
    }
}
