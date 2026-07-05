use image::{DynamicImage, ImageReader};
use std::path::Path;

use vidx_core::VidxError;

const DEFAULT_THUMB_SIZE: u32 = 16;

/// Build a small grayscale thumbnail signature for frame-delta deduplication.
pub fn luma_thumb_from_path(path: &Path) -> Result<Vec<u8>, VidxError> {
    let img = ImageReader::open(path)
        .map_err(|e| VidxError::Vision(format!("Failed to open image: {}", e)))?
        .decode()
        .map_err(|e| VidxError::Vision(format!("Failed to decode image: {}", e)))?;

    Ok(luma_thumb_from_image(&img, DEFAULT_THUMB_SIZE))
}

/// Build a grayscale thumbnail signature from an image.
pub fn luma_thumb_from_image(img: &DynamicImage, size: u32) -> Vec<u8> {
    img.resize_exact(size, size, image::imageops::FilterType::Triangle)
        .to_luma8()
        .into_raw()
}

/// Mean absolute per-pixel difference between two grayscale thumbnails.
pub fn mean_abs_delta(left: &[u8], right: &[u8]) -> f64 {
    if left.is_empty() || left.len() != right.len() {
        return f64::INFINITY;
    }

    let total: u64 = left
        .iter()
        .zip(right)
        .map(|(a, b)| a.abs_diff(*b) as u64)
        .sum();

    total as f64 / left.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, GrayImage, Luma};

    #[test]
    fn test_mean_abs_delta_identical_is_zero() {
        let thumb = vec![10, 10, 10, 10];
        assert_eq!(mean_abs_delta(&thumb, &thumb), 0.0);
    }

    #[test]
    fn test_mean_abs_delta_is_average_absolute_difference() {
        assert_eq!(mean_abs_delta(&[0, 0, 0, 0], &[4, 0, 0, 0]), 1.0);
    }

    #[test]
    fn test_mean_abs_delta_mismatched_length_is_infinite() {
        assert!(mean_abs_delta(&[1, 2], &[1, 2, 3]).is_infinite());
    }

    #[test]
    fn test_luma_thumb_from_image_has_requested_size() {
        let image = GrayImage::from_fn(8, 8, |x, y| Luma([((x + y) * 8) as u8]));
        let thumb = luma_thumb_from_image(&DynamicImage::ImageLuma8(image), 4);
        assert_eq!(thumb.len(), 16);
    }
}
