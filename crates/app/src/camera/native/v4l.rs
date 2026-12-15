//! Camera backend for Linux on top of `Video4Linux`.
//!
//! `nokhwa` refuses cameras that are currently set to a format it does not know and
//! misspells the gray format of infrared cameras, so this talks to the kernel directly.

use std::time::Duration;

use v4l::buffer::Type;
use v4l::context::{Node, enum_devices};
use v4l::frameinterval::FrameIntervalEnum;
use v4l::framesize::FrameSizeEnum;
use v4l::io::mmap::Stream;
use v4l::io::traits::CaptureStream;
use v4l::video::Capture;
use v4l::video::capture::Parameters;
use v4l::{Device as Camera, Format, FourCC, Fraction};

use super::{Encoding, decode};
use crate::camera::{Device, Frame};

/// How long to wait for a frame before giving up on the camera.
const TIMEOUT: Duration = Duration::from_secs(5);

/// Unreadable frames in a row after which the camera counts as broken.
///
/// Webcams tend to send a few truncated pictures after they were started.
const MAX_BROKEN: u32 = 30;

/// A way to run a camera.
#[derive(Debug, Clone, Copy)]
struct Mode {
    /// Kernel code of the pixel format.
    fourcc: FourCC,
    /// The same format for [`decode`].
    encoding: Encoding,
    /// Width in pixels.
    width: u32,
    /// Height in pixels.
    height: u32,
    /// Shortest time between frames in seconds.
    interval: Fraction,
}

impl Mode {
    /// Sort key: frame rate first, then size, then uncompressed before JPEG.
    fn rank(&self) -> (u32, u32, bool) {
        let rate = self.interval.denominator / self.interval.numerator.max(1);

        (
            rate,
            self.width * self.height,
            self.encoding != Encoding::Mjpeg,
        )
    }
}

/// Lists the devices that deliver pictures in a known format, in the kernel's order.
///
/// Every camera also has a metadata device of the same name, which is left out.
///
/// # Errors
///
/// Never; the signature is shared with the other backends.
#[expect(
    clippy::unnecessary_wraps,
    reason = "listing can fail in the other backend"
)]
pub fn list() -> Result<Vec<Device>, String> {
    let mut nodes = enum_devices();
    nodes.sort_by_key(Node::index);

    Ok(nodes
        .iter()
        .filter(|node| Camera::with_path(node.path()).is_ok_and(|camera| has_pictures(&camera)))
        .map(|node| {
            let path = node.path().display().to_string();

            Device {
                label: node.name().map_or_else(
                    || path.clone(),
                    |name| format!("{} ({path})", name.trim_end_matches([':', ' '])),
                ),
                id: path,
            }
        })
        .collect())
}

/// Whether a device offers at least one known picture format.
fn has_pictures(camera: &Camera) -> bool {
    camera
        .enum_formats()
        .is_ok_and(|formats| formats.iter().any(|f| encoding_of(f.fourcc).is_some()))
}

/// Maps a kernel format code to the encoding it stands for, if it is supported.
fn encoding_of(fourcc: FourCC) -> Option<Encoding> {
    match &fourcc.repr {
        b"MJPG" | b"JPEG" => Some(Encoding::Mjpeg),
        b"YUYV" => Some(Encoding::Yuyv),
        b"NV12" => Some(Encoding::Nv12),
        b"GREY" => Some(Encoding::Gray),
        b"RGB3" => Some(Encoding::Rgb),
        b"BGR3" => Some(Encoding::Bgr),
        _ => None,
    }
}

/// All supported modes of a camera.
fn modes(camera: &Camera) -> Vec<Mode> {
    let mut modes = Vec::new();

    for format in camera.enum_formats().unwrap_or_default() {
        let Some(encoding) = encoding_of(format.fourcc) else {
            continue;
        };

        for size in camera.enum_framesizes(format.fourcc).unwrap_or_default() {
            let (width, height) = match size.size {
                FrameSizeEnum::Discrete(size) => (size.width, size.height),
                FrameSizeEnum::Stepwise(range) => (range.max_width, range.max_height),
            };
            let intervals = camera
                .enum_frameintervals(format.fourcc, width, height)
                .unwrap_or_default();

            modes.extend(intervals.into_iter().map(|interval| Mode {
                fourcc: format.fourcc,
                encoding,
                width,
                height,
                interval: match interval.interval {
                    FrameIntervalEnum::Discrete(interval) => interval,
                    FrameIntervalEnum::Stepwise(range) => range.min,
                },
            }));
        }
    }

    modes
}

/// An open, streaming camera.
pub struct Source {
    /// The memory-mapped buffer queue; keeps the device open.
    stream: Stream<'static>,
    /// Encoding of the frames.
    encoding: Encoding,
    /// Frame width in pixels.
    width: usize,
    /// Frame height in pixels.
    height: usize,
    /// Mean brightness of the last frame that was passed on.
    brightness: u32,
}

impl Source {
    /// Opens the camera at the given path at its highest frame rate, then highest resolution.
    ///
    /// # Errors
    ///
    /// Fails if the camera is gone, in use or offers no usable format.
    pub fn open(path: &str) -> Result<Self, String> {
        let camera = Camera::with_path(path).map_err(|error| error.to_string())?;
        let mode = modes(&camera)
            .into_iter()
            .max_by_key(Mode::rank)
            .ok_or("the camera offers no supported picture format")?;
        let format = camera
            .set_format(&Format::new(mode.width, mode.height, mode.fourcc))
            .map_err(|error| error.to_string())?;
        let encoding = encoding_of(format.fourcc)
            .ok_or_else(|| format!("the camera insists on format {}", format.fourcc))?;

        // Cameras without adjustable frame rate refuse this, which is fine.
        camera.set_params(&Parameters::new(mode.interval)).ok();

        let mut stream =
            Stream::new(&camera, Type::VideoCapture).map_err(|error| error.to_string())?;
        stream.set_timeout(TIMEOUT);

        Ok(Self {
            stream,
            encoding,
            width: format.width as usize,
            height: format.height as usize,
            brightness: 0,
        })
    }

    /// Waits for the next useful frame.
    ///
    /// Infrared cameras for face login light up only every other frame. The dark one in
    /// between is skipped, but never two in a row, in case it really got dark.
    ///
    /// # Errors
    ///
    /// Fails if the camera stops delivering or sends only broken pictures.
    pub fn next_frame(&mut self) -> Result<Frame, String> {
        let mut frame = self.next_readable()?;

        if self.encoding == Encoding::Gray {
            if 2 * brightness(&frame) < self.brightness {
                frame = self.next_readable()?;
            }

            self.brightness = brightness(&frame);
        }

        Ok(frame)
    }

    /// Waits for the next frame that can be decoded.
    fn next_readable(&mut self) -> Result<Frame, String> {
        let mut broken = 0;

        loop {
            let (buffer, meta) = self.stream.next().map_err(|error| error.to_string())?;
            let used = buffer.get(..meta.bytesused as usize).unwrap_or(buffer);

            match decode(used, self.encoding, self.width, self.height) {
                Ok(frame) => return Ok(frame),
                Err(error) if broken >= MAX_BROKEN => return Err(error),
                Err(_) => broken += 1,
            }
        }
    }
}

/// Mean brightness of a gray frame, in `0..=255`.
fn brightness(frame: &Frame) -> u32 {
    let pixels = frame.rgba.as_chunks::<4>().0;
    let sum: u64 = pixels.iter().map(|pixel| u64::from(pixel[0])).sum();

    (sum / pixels.len().max(1) as u64) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frame rate beats size, and size beats the encoding.
    #[test]
    fn ranks_modes() {
        let mode = |encoding, width, rate| Mode {
            fourcc: FourCC::new(b"MJPG"),
            encoding,
            width,
            height: 480,
            interval: Fraction::new(1, rate),
        };
        let slow = mode(Encoding::Yuyv, 1920, 5);
        let small = mode(Encoding::Yuyv, 640, 30);
        let large = mode(Encoding::Mjpeg, 1280, 30);

        assert!(small.rank() > slow.rank());
        assert!(large.rank() > small.rank());
        assert!(mode(Encoding::Yuyv, 1280, 30).rank() > large.rank());
    }
}
