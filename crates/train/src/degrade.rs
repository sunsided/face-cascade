//! Simulation of cheap cameras in difficult light, to make training images harder.
//!
//! WIDER FACE consists of press photos. Webcams and small embedded cameras add what
//! those lack: light from one side, under-exposure, sensor noise and strong JPEG
//! compression. The steps run in the order in which they happen in a camera.

use facecascade::GrayImage;
use image::codecs::jpeg::JpegEncoder;
use image::{ExtendedColorType, ImageFormat};

/// Probability of each optional degradation step.
const STEP_PROBABILITY: f32 = 0.5;

/// Returns a copy of `image` as a cheap camera in random light might have taken it.
#[must_use]
pub fn degrade(image: &GrayImage, rng: &mut fastrand::Rng) -> GrayImage {
    let mut pixels: Vec<f32> = image.data().iter().map(|&p| f32::from(p)).collect();

    if rng.f32() < STEP_PROBABILITY {
        light_from_side(&mut pixels, image.width(), image.height(), rng);
    }

    if rng.f32() < STEP_PROBABILITY {
        let gamma = between(rng, -1.0, 1.0).exp2();

        for pixel in &mut pixels {
            *pixel = 255.0 * (*pixel / 255.0).powf(gamma);
        }
    }

    if rng.f32() < STEP_PROBABILITY {
        let exposure = between(rng, 0.15, 1.0);

        for pixel in &mut pixels {
            *pixel *= exposure;
        }
    }

    let noise = between(rng, 0.0, 10.0);
    let data = pixels
        .iter()
        .map(|p| (p + noise * gaussian(rng)).round() as u8)
        .collect();
    let captured =
        GrayImage::new(image.width(), image.height(), data).expect("one output per input pixel");

    if rng.f32() < STEP_PROBABILITY {
        recompress(&captured, rng.u8(20..=60))
    } else {
        captured
    }
}

/// Returns a copy of `image` that is lit from a random side.
#[must_use]
pub fn relight(image: &GrayImage, rng: &mut fastrand::Rng) -> GrayImage {
    let (width, height) = (image.width(), image.height());
    let mut pixels: Vec<f32> = image.data().iter().map(|&p| f32::from(p)).collect();
    light_from_side(&mut pixels, width, height, rng);
    let data = pixels.iter().map(|p| p.round() as u8).collect();

    GrayImage::new(width, height, data).expect("one output per input pixel")
}

/// Darkens one side of the image along a soft edge of random direction, place and width.
fn light_from_side(pixels: &mut [f32], width: usize, height: usize, rng: &mut fastrand::Rng) {
    let (sin, cos) = between(rng, 0.0, core::f32::consts::TAU).sin_cos();
    let side = width.min(height) as f32;
    let edge = between(rng, -0.2, 0.2);
    let softness = between(rng, 0.1, 0.8);
    let shade = between(rng, 0.12, 0.7);

    for (index, pixel) in pixels.iter_mut().enumerate() {
        let x = ((index % width) as f32 - width as f32 / 2.0) / side;
        let y = ((index / width) as f32 - height as f32 / 2.0) / side;
        let lit = ((x * cos + y * sin - edge) / softness + 0.5).clamp(0.0, 1.0);
        *pixel *= shade + (1.0 - shade) * lit;
    }
}

/// Sends the image through JPEG at the given quality (1 to 100, higher is better).
fn recompress(image: &GrayImage, quality: u8) -> GrayImage {
    let mut bytes = Vec::new();
    JpegEncoder::new_with_quality(&mut bytes, quality)
        .encode(
            image.data(),
            image.width() as u32,
            image.height() as u32,
            ExtendedColorType::L8,
        )
        .expect("a small gray image encodes into memory");
    let decoded = image::load_from_memory_with_format(&bytes, ImageFormat::Jpeg)
        .expect("a freshly encoded image decodes")
        .to_luma8();

    GrayImage::new(image.width(), image.height(), decoded.into_raw())
        .expect("JPEG keeps the dimensions")
}

/// Uniform random number in `low..high`.
pub fn between(rng: &mut fastrand::Rng, low: f32, high: f32) -> f32 {
    low + rng.f32() * (high - low)
}

/// Approximately normal random number with unit variance: a sum of twelve uniform ones.
fn gaussian(rng: &mut fastrand::Rng) -> f32 {
    (0..12).map(|_| rng.f32()).sum::<f32>() - 6.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Degrading keeps the dimensions, is reproducible per seed and changes the pixels.
    #[test]
    fn keeps_size_and_is_deterministic() {
        let image = GrayImage::new(40, 30, vec![120; 1200]).unwrap();
        let first = degrade(&image, &mut fastrand::Rng::with_seed(3));
        let second = degrade(&image, &mut fastrand::Rng::with_seed(3));

        assert_eq!((first.width(), first.height()), (40, 30));
        assert_eq!(first, second);
        assert_ne!(first, image);
    }
}
