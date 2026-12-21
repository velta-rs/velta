use std::io::Cursor;

use base64::Engine as _;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

use crate::archs::config::{ModelConfig, PreQuantFormat, VisionConfig};
use crate::archs::unified::load_linear;
use crate::core::backend::{BackendTensor, LinearWeight, OpBackend};
use crate::core::tensor::{DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::primitives::norm::RmsNorm;
use crate::weights::{upload_linear_weight, QuantCacheSession, QuantConfig, SafetensorsLoader};

/// Maximum accepted raw image payload size (16 MiB) enforced BEFORE decoding.
pub const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum accepted image width or height (4096 px) enforced BEFORE pixel allocation.
pub const MAX_IMAGE_DIM: usize = 4096;
/// Maximum accepted pixel count (`width * height <= 4_194_304`, e.g. 2048x2048) enforced BEFORE pixel allocation.
pub const MAX_IMAGE_PIXELS: usize = 4_194_304;

/// Standard Qwen-VL / OpenAI CLIP RGB normalization mean.
pub const DEFAULT_IMAGE_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
/// Standard Qwen-VL / OpenAI CLIP RGB normalization std.
pub const DEFAULT_IMAGE_STD: [f32; 3] = [0.26862954, 0.261_302_6, 0.275_777_1];

const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Decoded RGB8 image buffer (`rgb.len() == width * height * 3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Smart-resized and patchified image ready for [`VisionEncoder::encode_preprocessed`].
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// Patch matrix `[num_patches, in_channels * patch_size * patch_size]` in `F32`,
    /// ordered in `spatial_merge_size x spatial_merge_size` spatial blocks so `PatchMerger`
    /// reshapes directly without permutation.
    pub patches: HostTensor,
    /// Pre-merge patch grid `(grid_t, grid_h, grid_w)` (for single images `grid_t == 1`).
    pub grid_thw: (usize, usize, usize),
    pub resized_width: usize,
    pub resized_height: usize,
}

impl PreprocessedImage {
    /// Number of merged visual tokens emitted after `spatial_merge_size x spatial_merge_size` pooling.
    pub fn merged_tokens(&self, spatial_merge_size: usize) -> usize {
        let (t, h, w) = self.merged_grid_thw(spatial_merge_size);
        t * h * w
    }

    /// Post-merge 3D grid `(grid_t, grid_h / merge, grid_w / merge)` used for MRoPE positions.
    pub fn merged_grid_thw(&self, spatial_merge_size: usize) -> (usize, usize, usize) {
        let m = spatial_merge_size.max(1);
        (self.grid_thw.0, self.grid_thw.1 / m, self.grid_thw.2 / m)
    }
}

fn validate_dimensions(width: usize, height: usize) -> InferResult<()> {
    if width == 0 || height == 0 {
        return Err(InferError::Runtime(format!(
            "invalid image dimensions {width}x{height} (must be non-zero)"
        )));
    }
    if width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(InferError::Runtime(format!(
            "image dimensions {width}x{height} exceed MAX_IMAGE_DIM ({MAX_IMAGE_DIM})"
        )));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| InferError::Runtime("image pixel count overflow".into()))?;
    if pixels > MAX_IMAGE_PIXELS {
        return Err(InferError::Runtime(format!(
            "image pixel count {pixels} ({width}x{height}) exceeds MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})"
        )));
    }
    Ok(())
}

/// Auto-detect PNG (`\x89PNG`) or JPEG (`\xFF\xD8`) bytes and decode to RGB8 while enforcing
/// strict size, dimension, and pixel-count DoS caps BEFORE allocating the pixel buffer.
pub fn decode_image_bytes(bytes: &[u8]) -> InferResult<DecodedImage> {
    if bytes.is_empty() {
        return Err(InferError::Runtime("empty image payload".into()));
    }
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(InferError::Runtime(format!(
            "image payload {} bytes exceeds MAX_IMAGE_BYTES ({MAX_IMAGE_BYTES})",
            bytes.len()
        )));
    }

    if bytes.len() >= PNG_MAGIC.len() && bytes[..PNG_MAGIC.len()] == PNG_MAGIC {
        decode_png_rgb8(bytes)
    } else if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        decode_jpeg_rgb8(bytes)
    } else {
        Err(InferError::Runtime(
            "unsupported image format (expected PNG or JPEG magic bytes)".into(),
        ))
    }
}

fn decode_png_rgb8(bytes: &[u8]) -> InferResult<DecodedImage> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_limits(png::Limits {
        bytes: MAX_IMAGE_PIXELS * 4,
    });
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| InferError::Runtime(format!("PNG header decode failed: {e}")))?;

    let width = reader.info().width as usize;
    let height = reader.info().height as usize;
    validate_dimensions(width, height)?;

    let out_len = reader.output_buffer_size();
    let max_frame_bytes = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| InferError::Runtime("PNG frame byte size overflow".into()))?;
    if out_len > max_frame_bytes {
        return Err(InferError::Runtime(format!(
            "PNG frame buffer {out_len} exceeds safe bound {max_frame_bytes}"
        )));
    }

    let mut raw = vec![0u8; out_len];
    let frame_info = reader
        .next_frame(&mut raw)
        .map_err(|e| InferError::Runtime(format!("PNG frame decode failed: {e}")))?;
    let data = &raw[..frame_info.buffer_size()];
    let num_pixels = width * height;

    let rgb = match frame_info.color_type {
        png::ColorType::Rgb => {
            if data.len() != num_pixels * 3 {
                return Err(InferError::Runtime(format!(
                    "PNG RGB byte count {} != expected {}",
                    data.len(),
                    num_pixels * 3
                )));
            }
            data.to_vec()
        }
        png::ColorType::Rgba => {
            if data.len() != num_pixels * 4 {
                return Err(InferError::Runtime(format!(
                    "PNG RGBA byte count {} != expected {}",
                    data.len(),
                    num_pixels * 4
                )));
            }
            let mut out = Vec::with_capacity(num_pixels * 3);
            for px in data.as_chunks::<4>().0 {
                out.extend_from_slice(&px[..3]);
            }
            out
        }
        png::ColorType::Grayscale => {
            if data.len() != num_pixels {
                return Err(InferError::Runtime(format!(
                    "PNG Grayscale byte count {} != expected {num_pixels}",
                    data.len()
                )));
            }
            let mut out = Vec::with_capacity(num_pixels * 3);
            for &g in data {
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            if data.len() != num_pixels * 2 {
                return Err(InferError::Runtime(format!(
                    "PNG GrayscaleAlpha byte count {} != expected {}",
                    data.len(),
                    num_pixels * 2
                )));
            }
            let mut out = Vec::with_capacity(num_pixels * 3);
            for px in data.as_chunks::<2>().0 {
                let g = px[0];
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        other => {
            return Err(InferError::Runtime(format!(
                "unsupported expanded PNG color type {other:?}"
            )));
        }
    };

    Ok(DecodedImage { width, height, rgb })
}

fn decode_jpeg_rgb8(bytes: &[u8]) -> InferResult<DecodedImage> {
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(MAX_IMAGE_DIM)
        .set_max_height(MAX_IMAGE_DIM);
    let mut decoder = JpegDecoder::new_with_options(bytes, options);
    decoder
        .decode_headers()
        .map_err(|e| InferError::Runtime(format!("JPEG header decode failed: {e}")))?;

    let (width, height) = decoder
        .dimensions()
        .ok_or_else(|| InferError::Runtime("JPEG missing dimensions after decode_headers".into()))?;
    validate_dimensions(width, height)?;

    let pixels = decoder
        .decode()
        .map_err(|e| InferError::Runtime(format!("JPEG pixel decode failed: {e}")))?;
    let num_pixels = width * height;
    let rgb = if pixels.len() == num_pixels * 3 {
        pixels
    } else if pixels.len() == num_pixels {
        let mut out = Vec::with_capacity(num_pixels * 3);
        for &g in &pixels {
            out.extend_from_slice(&[g, g, g]);
        }
        out
    } else {
        return Err(InferError::Runtime(format!(
            "JPEG decoded {} bytes for {width}x{height} image (expected {} or {num_pixels})",
            pixels.len(),
            num_pixels * 3
        )));
    };

    Ok(DecodedImage { width, height, rgb })
}

/// Decode a `data:image/<fmt>;base64,<payload>` URL into RGB8, enforcing [`MAX_IMAGE_BYTES`],
/// [`MAX_IMAGE_DIM`], and [`MAX_IMAGE_PIXELS`] BEFORE base64 or pixel buffer allocation.
pub fn decode_data_url(url: &str) -> InferResult<DecodedImage> {
    let trimmed = url.trim();
    let rest = trimmed.strip_prefix("data:image/").ok_or_else(|| {
        InferError::Runtime("data URL must start with 'data:image/'".into())
    })?;
    let (fmt, b64_raw) = rest.split_once(";base64,").ok_or_else(|| {
        InferError::Runtime("data URL must contain ';base64,' separator".into())
    })?;
    if fmt.is_empty() || !fmt.chars().all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '-') {
        return Err(InferError::Runtime(format!(
            "invalid image MIME subtype in data URL: '{fmt}'"
        )));
    }

    // Strip optional MIME whitespace and enforce base64 length cap BEFORE decoding.
    let max_b64_len = (MAX_IMAGE_BYTES.div_ceil(3)) * 4;
    let non_ws_len = b64_raw.bytes().filter(|b| !b.is_ascii_whitespace()).count();
    if non_ws_len == 0 {
        return Err(InferError::Runtime("empty base64 payload in data URL".into()));
    }
    if non_ws_len > max_b64_len {
        return Err(InferError::Runtime(format!(
            "base64 image payload ({non_ws_len} chars) exceeds MAX_IMAGE_BYTES ({MAX_IMAGE_BYTES})"
        )));
    }

    let decoded = if non_ws_len == b64_raw.len() {
        base64::engine::general_purpose::STANDARD
            .decode(b64_raw)
            .map_err(|e| InferError::Runtime(format!("base64 decode failed: {e}")))?
    } else {
        let mut clean = Vec::with_capacity(non_ws_len);
        for &b in b64_raw.as_bytes() {
            if !b.is_ascii_whitespace() {
                clean.push(b);
            }
        }
        base64::engine::general_purpose::STANDARD
            .decode(&clean)
            .map_err(|e| InferError::Runtime(format!("base64 decode failed: {e}")))?
    };

    decode_image_bytes(&decoded)
}

/// Aspect-ratio-preserving smart resize to multiples of `patch_size * spatial_merge_size`,
/// CLIP RGB normalization (`DEFAULT_IMAGE_MEAN` / `DEFAULT_IMAGE_STD`), and spatial-merge-block
/// patch extraction `[num_patches, 3 * P * P]`.
pub fn preprocess_patches(
    img: &DecodedImage,
    patch_size: usize,
    spatial_merge_size: usize,
    max_side: usize,
) -> InferResult<PreprocessedImage> {
    preprocess_patches_with_norm(
        img,
        patch_size,
        spatial_merge_size,
        max_side,
        DEFAULT_IMAGE_MEAN,
        DEFAULT_IMAGE_STD,
    )
}

/// Aspect-ratio-preserving smart resize to multiples of `patch_size * spatial_merge_size`,
/// RGB normalization with explicit `(mean, std)` (e.g. `[0.5, 0.5, 0.5]` for Qwen4-VL or CLIP
/// defaults for Qwen2.5/3.5-VL), and spatial-merge-block patch extraction `[num_patches, 3 * P * P]`.
pub fn preprocess_patches_with_norm(
    img: &DecodedImage,
    patch_size: usize,
    spatial_merge_size: usize,
    max_side: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> InferResult<PreprocessedImage> {
    if patch_size == 0 || spatial_merge_size == 0 {
        return Err(InferError::Config(format!(
            "invalid patch_size={patch_size} or spatial_merge_size={spatial_merge_size}"
        )));
    }
    for c in 0..3 {
        if !mean[c].is_finite() || !std[c].is_finite() || std[c] <= 0.0 {
            return Err(InferError::Config(format!(
                "invalid vision normalization at channel {c}: mean={}, std={}",
                mean[c], std[c]
            )));
        }
    }
    validate_dimensions(img.width, img.height)?;
    let expected_rgb = img.width * img.height * 3;
    if img.rgb.len() != expected_rgb {
        return Err(InferError::Shape(format!(
            "DecodedImage rgb len {} != width*height*3 ({expected_rgb})",
            img.rgb.len()
        )));
    }

    let factor = patch_size.checked_mul(spatial_merge_size).ok_or_else(|| {
        InferError::Config("patch_size * spatial_merge_size overflow".into())
    })?;
    let capped_max_side = max_side.min(MAX_IMAGE_DIM).max(factor);
    let max_aligned = (capped_max_side / factor).max(1) * factor;

    // Preserve aspect ratio while clamping the longer side to `max_aligned`.
    let longest = img.width.max(img.height) as f64;
    let scale = if longest > max_aligned as f64 {
        (max_aligned as f64) / longest
    } else {
        1.0
    };
    let mut target_w = (((img.width as f64) * scale / (factor as f64)).round().max(1.0) as usize)
        * factor;
    let mut target_h = (((img.height as f64) * scale / (factor as f64)).round().max(1.0) as usize)
        * factor;
    target_w = target_w.min(max_aligned);
    target_h = target_h.min(max_aligned);

    // Ensure resized dimensions also obey `MAX_IMAGE_PIXELS`.
    while target_w * target_h > MAX_IMAGE_PIXELS && (target_w > factor || target_h > factor) {
        if target_w >= target_h && target_w > factor {
            target_w -= factor;
        } else if target_h > factor {
            target_h -= factor;
        } else {
            break;
        }
    }
    validate_dimensions(target_w, target_h)?;

    // Bilinear resize into normalized f32 `[target_h, target_w, 3]`.
    let mut norm_rgb = vec![0.0f32; target_h * target_w * 3];
    let scale_y = (img.height as f64) / (target_h as f64);
    let scale_x = (img.width as f64) / (target_w as f64);
    for dy in 0..target_h {
        let sy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (img.height - 1) as f64);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(img.height - 1);
        let wy = (sy - y0 as f64) as f32;
        for dx in 0..target_w {
            let sx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (img.width - 1) as f64);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(img.width - 1);
            let wx = (sx - x0 as f64) as f32;

            let i00 = (y0 * img.width + x0) * 3;
            let i01 = (y0 * img.width + x1) * 3;
            let i10 = (y1 * img.width + x0) * 3;
            let i11 = (y1 * img.width + x1) * 3;
            let dst = (dy * target_w + dx) * 3;

            for c in 0..3 {
                let top =
                    (img.rgb[i00 + c] as f32) * (1.0 - wx) + (img.rgb[i01 + c] as f32) * wx;
                let bot =
                    (img.rgb[i10 + c] as f32) * (1.0 - wx) + (img.rgb[i11 + c] as f32) * wx;
                let val = (top * (1.0 - wy) + bot * wy) / 255.0;
                norm_rgb[dst + c] = (val - mean[c]) / std[c];
            }
        }
    }

    // Extract patches grouped by `spatial_merge_size x spatial_merge_size` super-blocks,
    // with CHW `[3, patch_size, patch_size]` layout inside each patch row.
    let grid_h = target_h / patch_size;
    let grid_w = target_w / patch_size;
    let num_patches = grid_h * grid_w;
    let patch_dim = 3 * patch_size * patch_size;
    let mut patch_vals = Vec::with_capacity(num_patches * patch_dim);

    let blocks_h = grid_h / spatial_merge_size;
    let blocks_w = grid_w / spatial_merge_size;
    for bh in 0..blocks_h {
        for bw in 0..blocks_w {
            for mh in 0..spatial_merge_size {
                for mw in 0..spatial_merge_size {
                    let py_base = (bh * spatial_merge_size + mh) * patch_size;
                    let px_base = (bw * spatial_merge_size + mw) * patch_size;
                    for c in 0..3 {
                        for dy in 0..patch_size {
                            let row_off = (py_base + dy) * target_w;
                            for dx in 0..patch_size {
                                patch_vals.push(norm_rgb[(row_off + px_base + dx) * 3 + c]);
                            }
                        }
                    }
                }
            }
        }
    }

    let patches = HostTensor::from_f32(vec![num_patches, patch_dim], &patch_vals, DType::F32)?;
    Ok(PreprocessedImage {
        patches,
        grid_thw: (1, grid_h, grid_w),
        resized_width: target_w,
        resized_height: target_h,
    })
}

/// Build exact Qwen-VL / Qwen3.5 / Qwen4 3D MRoPE `(t, h, w)` position coordinates for a
/// multimodal token sequence containing text tokens and visual `image_token_id` spans,
/// starting from `start_pos` and returning `(positions, next_mrope_pos)`.
///
/// - Each text token advances all 3 axes uniformly: `[pos, pos, pos]`, `pos += 1`.
/// - Each image `i` with post-merge grid `(grid_t, grid_h, grid_w)` consumes `grid_t * grid_h * grid_w`
///   contiguous `image_token_id` tokens with coordinates `[pos + t, pos + h, pos + w]` and advances
///   `pos += max(grid_t, grid_h, grid_w)`.
pub fn build_multimodal_mrope_positions(
    token_ids: &[u32],
    image_token_id: u32,
    image_grids: &[(usize, usize, usize)],
    start_pos: usize,
) -> InferResult<(Vec<[usize; 3]>, usize)> {
    let mut positions = Vec::with_capacity(token_ids.len());
    let mut cur_pos = start_pos;
    let mut img_idx = 0usize;
    let mut i = 0usize;

    while i < token_ids.len() {
        if token_ids[i] != image_token_id {
            positions.push([cur_pos, cur_pos, cur_pos]);
            cur_pos += 1;
            i += 1;
        } else {
            let &(gt, gh, gw) = image_grids.get(img_idx).ok_or_else(|| {
                InferError::Shape(format!(
                    "found extra image_token_id ({image_token_id}) at offset {i}, but only {} image_grids provided",
                    image_grids.len()
                ))
            })?;
            let expected = gt
                .checked_mul(gh)
                .and_then(|v| v.checked_mul(gw))
                .ok_or_else(|| InferError::Shape("image grid token count overflow".into()))?;
            if expected == 0 {
                return Err(InferError::Shape(format!(
                    "image {img_idx} has zero-sized grid ({gt}, {gh}, {gw})"
                )));
            }
            if i + expected > token_ids.len()
                || !token_ids[i..i + expected]
                    .iter()
                    .all(|&tok| tok == image_token_id)
            {
                return Err(InferError::Shape(format!(
                    "image {img_idx} at offset {i} requires {expected} contiguous image_token_id ({image_token_id}) tokens"
                )));
            }
            for t in 0..gt {
                for h in 0..gh {
                    for w in 0..gw {
                        positions.push([cur_pos + t, cur_pos + h, cur_pos + w]);
                    }
                }
            }
            cur_pos += gt.max(gh).max(gw);
            i += expected;
            img_idx += 1;
        }
    }

    if img_idx != image_grids.len() {
        return Err(InferError::Shape(format!(
            "consumed {img_idx} image_grids, expected {} (missing image_token_id spans in token_ids)",
            image_grids.len()
        )));
    }

    Ok((positions, cur_pos))
}

#[derive(Clone)]
struct VisionNorm {
    rms: RmsNorm,
    weight_f32: Vec<f32>,
    bias_f32: Option<Vec<f32>>,
    eps: f64,
}

impl VisionNorm {
    fn load(
        loader: &mut SafetensorsLoader,
        base: &str,
        backend: &dyn OpBackend,
        eps: f64,
    ) -> InferResult<Self> {
        let w_key = format!("{base}.weight");
        let w_host = loader.read_tensor_owned(&w_key)?;
        let weight_f32 = w_host.to_f32_vec()?;
        let rms = RmsNorm::from_host(backend, &w_host, eps, false)?;
        let bias_key = format!("{base}.bias");
        let bias_f32 = if loader.contains(&bias_key) {
            Some(loader.read_tensor_owned(&bias_key)?.to_f32_vec()?)
        } else {
            None
        };
        Ok(Self {
            rms,
            weight_f32,
            bias_f32,
            eps,
        })
    }

    /// True mean-centered `LayerNorm` when `bias` is present (ViT/CLIP/Qwen3-VL/Qwen3.5-VL),
    /// or fast on-device `RMSNorm` when `bias` is absent (Qwen2.5-VL).
    fn forward(&self, backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
        let Some(ref bias) = self.bias_f32 else {
            return self.rms.forward(backend, x);
        };
        let sh = x.shape();
        if sh.is_empty() {
            return Err(InferError::Shape("VisionNorm LayerNorm received 0D tensor".into()));
        }
        let d = *sh.last().unwrap();
        if d == 0 {
            return Err(InferError::Shape(
                "VisionNorm LayerNorm received zero-width last dimension".into(),
            ));
        }
        if self.weight_f32.len() != d || bias.len() != d {
            return Err(InferError::Shape(format!(
                "VisionNorm LayerNorm dim mismatch: x_last={d}, w={}, b={}",
                self.weight_f32.len(),
                bias.len()
            )));
        }
        let xv = backend.download(x)?.to_f32_vec()?;
        let rows = xv.len() / d;
        let mut out = vec![0.0f32; xv.len()];
        let inv_d = 1.0f64 / (d as f64);
        for r in 0..rows {
            let row = &xv[r * d..(r + 1) * d];
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() * inv_d;
            let var = row
                .iter()
                .map(|&v| {
                    let diff = (v as f64) - mean;
                    diff * diff
                })
                .sum::<f64>()
                * inv_d;
            let inv_std = 1.0f64 / (var + self.eps).sqrt();
            let dst = &mut out[r * d..(r + 1) * d];
            for j in 0..d {
                let norm = ((row[j] as f64) - mean) * inv_std;
                dst[j] = (norm * (self.weight_f32[j] as f64) + (bias[j] as f64)) as f32;
            }
        }
        backend.upload(&HostTensor::from_f32(sh.to_vec(), &out, x.dtype())?)
    }
}

#[derive(Clone)]
struct VisionBlock {
    norm1: VisionNorm,
    qkv: LinearWeight,
    proj: LinearWeight,
    norm2: VisionNorm,
    mlp_fc1: LinearWeight,
    mlp_fc2: LinearWeight,
    mlp_gate: Option<LinearWeight>,
    num_heads: usize,
    head_dim: usize,
}

#[derive(Clone)]
struct PatchMerger {
    norm: VisionNorm,
    fc1: LinearWeight,
    fc2: LinearWeight,
    spatial_merge_size: usize,
}

/// Pure-Rust Vision Transformer (`ViT`) + spatial [`PatchMerger`] matching `model.visual.*`
/// checkpoints (Qwen3.5-VL / Qwen4-VL).
#[derive(Clone)]
pub struct VisionEncoder {
    pub config: VisionConfig,
    patch_embed: LinearWeight,
    /// Optional 2D learnable positional embedding table cached on host `(vals_f32, num_pos, hidden)`
    /// for 2D bilinear interpolation and `(bh, bw, mh, mw)` spatial-merge-block permutation.
    pos_embed: Option<(Vec<f32>, usize, usize)>,
    blocks: Vec<VisionBlock>,
    merger: PatchMerger,
    pub max_side: usize,
}

impl VisionEncoder {
    /// Detect and stream-load `model.visual.*` (or `visual.*`) weights when `config.vision_config`
    /// is present and visual tensors exist in `loader`. Returns `Ok(None)` for text-only checkpoints.
    #[allow(clippy::too_many_arguments)]
    pub fn try_load(
        loader: &mut SafetensorsLoader,
        config: &ModelConfig,
        backend: &dyn OpBackend,
        quant_cfg: &QuantConfig,
        pre_quant: Option<&PreQuantFormat>,
        mut cache: Option<&mut QuantCacheSession>,
    ) -> InferResult<Option<Self>> {
        let Some(vcfg) = config.vision_config.clone() else {
            return Ok(None);
        };
        let vp = if loader.contains("model.visual.patch_embed.proj.weight") {
            "model.visual."
        } else if loader.contains("visual.patch_embed.proj.weight") {
            "visual."
        } else {
            return Ok(None);
        };

        if vcfg.num_heads == 0 || !vcfg.hidden_size.is_multiple_of(vcfg.num_heads) {
            return Err(InferError::Config(format!(
                "vision_config hidden_size ({}) must be divisible by num_heads ({})",
                vcfg.hidden_size, vcfg.num_heads
            )));
        }
        let head_dim = vcfg.hidden_size / vcfg.num_heads;
        // `Qwen4MoeVisionBlock` and `Qwen4MoeVisionPatchMerger` use fixed `nn.LayerNorm(..., eps=1e-6)`
        // (`ref_hf_modeling_qwen4_moe.py:1819, 1930-1931`), independent of LLM `rms_norm_eps`.
        let eps = 1e-6;

        // Patch embedding projection supports 2D `[H, patch_dim]`, 4D Conv2d `[H, C, P, P]`,
        // or 5D Conv3d `[H, C, T, P, P]` flattened cleanly to 2D `[H, in_dim]`.
        let proj_key = format!("{vp}patch_embed.proj.weight");
        let mut proj_w = loader.read_tensor_owned(&proj_key)?;
        if proj_w.shape.len() > 2 {
            let out_f = proj_w.shape[0];
            let in_f = proj_w.num_elems() / out_f.max(1);
            proj_w.shape = vec![out_f, in_f];
        }
        let proj_bias_key = format!("{vp}patch_embed.proj.bias");
        let proj_b = if loader.contains(&proj_bias_key) {
            Some(loader.read_tensor_owned(&proj_bias_key)?)
        } else {
            None
        };
        let patch_embed = upload_linear_weight(
            &proj_key,
            &proj_w,
            proj_b.as_ref(),
            backend,
            quant_cfg,
            cache.as_deref_mut(),
        )?;

        let pos_key = format!("{vp}pos_embed.weight");
        let pos_embed = if loader.contains(&pos_key) {
            let pe = loader.read_tensor_owned(&pos_key)?;
            if pe.shape.len() != 2 {
                return Err(InferError::Shape(format!(
                    "VisionEncoder pos_embed.weight must be 2D [num_pos, H], got {:?}",
                    pe.shape
                )));
            }
            Some((pe.to_f32_vec()?, pe.shape[0], pe.shape[1]))
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(vcfg.depth);
        for i in 0..vcfg.depth {
            let bp = format!("{vp}blocks.{i}.");
            let norm1 = VisionNorm::load(loader, &format!("{bp}norm1"), backend, eps)?;
            let qkv = load_linear(
                loader,
                &format!("{bp}attn.qkv"),
                backend,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?;
            let proj = load_linear(
                loader,
                &format!("{bp}attn.proj"),
                backend,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?;
            let norm2 = VisionNorm::load(loader, &format!("{bp}norm2"), backend, eps)?;

            let (mlp_fc1, mlp_fc2, mlp_gate) =
                if has_linear(loader, &format!("{bp}mlp.linear_fc1")) {
                    let fc1 = load_linear(
                        loader,
                        &format!("{bp}mlp.linear_fc1"),
                        backend,
                        quant_cfg,
                        pre_quant,
                        cache.as_deref_mut(),
                    )?;
                    let fc2 = load_linear(
                        loader,
                        &format!("{bp}mlp.linear_fc2"),
                        backend,
                        quant_cfg,
                        pre_quant,
                        cache.as_deref_mut(),
                    )?;
                    (fc1, fc2, None)
                } else if has_linear(loader, &format!("{bp}mlp.fc1")) {
                    let fc1 = load_linear(
                        loader,
                        &format!("{bp}mlp.fc1"),
                        backend,
                        quant_cfg,
                        pre_quant,
                        cache.as_deref_mut(),
                    )?;
                    let fc2 = load_linear(
                        loader,
                        &format!("{bp}mlp.fc2"),
                        backend,
                        quant_cfg,
                        pre_quant,
                        cache.as_deref_mut(),
                    )?;
                    (fc1, fc2, None)
                } else {
                    let gate = load_linear(
                        loader,
                        &format!("{bp}mlp.gate_proj"),
                        backend,
                        quant_cfg,
                        pre_quant,
                        cache.as_deref_mut(),
                    )?;
                    let up = load_linear(
                        loader,
                        &format!("{bp}mlp.up_proj"),
                        backend,
                        quant_cfg,
                        pre_quant,
                        cache.as_deref_mut(),
                    )?;
                    let down = load_linear(
                        loader,
                        &format!("{bp}mlp.down_proj"),
                        backend,
                        quant_cfg,
                        pre_quant,
                        cache.as_deref_mut(),
                    )?;
                    (up, down, Some(gate))
                };

            blocks.push(VisionBlock {
                norm1,
                qkv,
                proj,
                norm2,
                mlp_fc1,
                mlp_fc2,
                mlp_gate,
                num_heads: vcfg.num_heads,
                head_dim,
            });
        }

        let merger_norm_base = if loader.contains(&format!("{vp}merger.norm.weight")) {
            format!("{vp}merger.norm")
        } else {
            format!("{vp}merger.ln_q")
        };
        let merger_norm = VisionNorm::load(loader, &merger_norm_base, backend, eps)?;
        let (merger_fc1, merger_fc2) = if has_linear(loader, &format!("{vp}merger.linear_fc1")) {
            let fc1 = load_linear(
                loader,
                &format!("{vp}merger.linear_fc1"),
                backend,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?;
            let fc2 = load_linear(
                loader,
                &format!("{vp}merger.linear_fc2"),
                backend,
                quant_cfg,
                pre_quant,
                cache,
            )?;
            (fc1, fc2)
        } else {
            let fc1 = load_linear(
                loader,
                &format!("{vp}merger.mlp.0"),
                backend,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?;
            let fc2 = load_linear(
                loader,
                &format!("{vp}merger.mlp.2"),
                backend,
                quant_cfg,
                pre_quant,
                cache,
            )?;
            (fc1, fc2)
        };

        let merger = PatchMerger {
            norm: merger_norm,
            fc1: merger_fc1,
            fc2: merger_fc2,
            spatial_merge_size: vcfg.spatial_merge_size.max(1),
        };

        Ok(Some(Self {
            config: vcfg,
            patch_embed,
            pos_embed,
            blocks,
            merger,
            max_side: 1024,
        }))
    }

    /// Preprocess and encode a [`DecodedImage`] into `(visual_embeds [merged_tokens, out_hidden_size], merged_grid_thw)`.
    pub fn encode_image(
        &self,
        backend: &dyn OpBackend,
        img: &DecodedImage,
    ) -> InferResult<(BackendTensor, (usize, usize, usize))> {
        let prep = preprocess_patches_with_norm(
            img,
            self.config.patch_size,
            self.config.spatial_merge_size,
            self.max_side,
            self.config.image_mean,
            self.config.image_std,
        )?;
        let embeds = self.encode_preprocessed(backend, &prep)?;
        let grid = prep.merged_grid_thw(self.config.spatial_merge_size);
        Ok((embeds, grid))
    }

    /// Encode already-preprocessed patches `[num_patches, patch_dim]` into `[merged_tokens, out_hidden_size]`.
    pub fn encode_preprocessed(
        &self,
        backend: &dyn OpBackend,
        prep: &PreprocessedImage,
    ) -> InferResult<BackendTensor> {
        let num_patches = prep.patches.shape[0];
        let base_patch_dim = prep.patches.shape[1];
        let expected_in = self.patch_embed.in_features();

        // Support both 2D/4D Conv2d (`expected_in == C*P*P`) and Qwen-VL 5D Conv3d (`expected_in == C*T*P*P`).
        let patches_host = if expected_in == base_patch_dim {
            prep.patches.cast_to(backend.compute_dtype())?
        } else if expected_in > base_patch_dim && expected_in.is_multiple_of(base_patch_dim) {
            let t_repeat = expected_in / base_patch_dim;
            let c = self.config.in_channels.max(1);
            let spatial = base_patch_dim / c;
            let src = prep.patches.to_f32_vec()?;
            let mut tiled = Vec::with_capacity(num_patches * expected_in);
            for p in 0..num_patches {
                let row = &src[p * base_patch_dim..(p + 1) * base_patch_dim];
                for ch in 0..c {
                    let plane = &row[ch * spatial..(ch + 1) * spatial];
                    for _ in 0..t_repeat {
                        tiled.extend_from_slice(plane);
                    }
                }
            }
            HostTensor::from_f32(
                vec![num_patches, expected_in],
                &tiled,
                backend.compute_dtype(),
            )?
        } else {
            return Err(InferError::Shape(format!(
                "VisionEncoder patch_embed expects in_features={expected_in}, got patch_dim={base_patch_dim}"
            )));
        };

        let patches_dev = backend.upload(&patches_host)?;
        let mut hidden = self.patch_embed.forward(backend, &patches_dev)?;

        if let Some((ref pos_f32, num_pos, h)) = self.pos_embed {
            let (_, grid_h, grid_w) = prep.grid_thw;
            let aligned = interpolate_and_permute_pos_embed(
                pos_f32,
                num_pos,
                h,
                grid_h,
                grid_w,
                self.merger.spatial_merge_size,
                self.config.align_corners_pos_embed,
            )?;
            let pos_dev = backend.upload(&HostTensor::from_f32(
                vec![num_patches, h],
                &aligned,
                backend.compute_dtype(),
            )?)?;
            hidden = backend.add(&hidden, &pos_dev)?;
        }

        let head_dim = self.config.hidden_size / self.config.num_heads.max(1);
        let vision_rope = if self.config.vision_rope_theta > 0.0 {
            Some(build_vision_axial_rope(
                prep.grid_thw,
                self.merger.spatial_merge_size,
                head_dim,
                self.config.vision_rope_theta,
            )?)
        } else {
            None
        };
        let rope_ref = vision_rope
            .as_ref()
            .map(|(c, s)| (c.as_slice(), s.as_slice()));

        for block in &self.blocks {
            let normed1 = block.norm1.forward(backend, &hidden)?;
            let attn_out = vision_bidirectional_attn(backend, block, &normed1, rope_ref)?;
            hidden = backend.add(&hidden, &attn_out)?;

            let normed2 = block.norm2.forward(backend, &hidden)?;
            let mlp_out = if let Some(ref gate_w) = block.mlp_gate {
                let g = backend.silu(&gate_w.forward(backend, &normed2)?)?;
                let u = block.mlp_fc1.forward(backend, &normed2)?;
                let gu = backend.mul(&g, &u)?;
                block.mlp_fc2.forward(backend, &gu)?
            } else {
                let h1 = block.mlp_fc1.forward(backend, &normed2)?;
                let act = gelu_tanh(backend, &h1)?;
                block.mlp_fc2.forward(backend, &act)?
            };
            hidden = backend.add(&hidden, &mlp_out)?;
        }

        // Spatial PatchMerger: norm -> group `merge*merge` adjacent patches -> fc1 -> exact GELU -> fc2.
        let normed_m = self.merger.norm.forward(backend, &hidden)?;
        let merge_sq = self.merger.spatial_merge_size * self.merger.spatial_merge_size;
        if !num_patches.is_multiple_of(merge_sq) {
            return Err(InferError::Shape(format!(
                "VisionEncoder num_patches ({num_patches}) not divisible by spatial_merge_size^2 ({merge_sq})"
            )));
        }
        let merged_tokens = num_patches / merge_sq;
        let merged_in = backend.reshape(
            &normed_m,
            &[merged_tokens, merge_sq * self.config.hidden_size],
        )?;
        let m1 = self.merger.fc1.forward(backend, &merged_in)?;
        let m_act = gelu_exact(backend, &m1)?;
        self.merger.fc2.forward(backend, &m_act)
    }
}

/// 2D bilinear interpolation of row-major `[src_side, src_side, H]` learnable `pos_embed` onto
/// `(grid_h, grid_w)` (supporting PyTorch `align_corners=True` for Qwen4-VL and `align_corners=False`
/// for legacy ViTs), followed by `(bh, bw, mh, mw)` spatial-merge-block permutation matching
/// [`preprocess_patches`] verbatim.
fn interpolate_and_permute_pos_embed(
    pos_f32: &[f32],
    num_pos: usize,
    hidden: usize,
    grid_h: usize,
    grid_w: usize,
    merge: usize,
    align_corners: bool,
) -> InferResult<Vec<f32>> {
    let num_patches = grid_h * grid_w;
    if num_pos == 0 || hidden == 0 || pos_f32.len() != num_pos * hidden {
        return Err(InferError::Shape(format!(
            "pos_embed buffer len {} incompatible with [{num_pos}, {hidden}]",
            pos_f32.len()
        )));
    }
    let m = merge.max(1);
    let src_side = (num_pos as f64).sqrt().round() as usize;

    // 1. Bilinearly interpolate row-major `[src_side, src_side, H]` -> row-major `[grid_h, grid_w, H]`
    let mut grid_row_major = vec![0.0f32; num_patches * hidden];
    if src_side * src_side == num_pos && src_side > 0 {
        let scale_y = (src_side as f64) / (grid_h as f64);
        let scale_x = (src_side as f64) / (grid_w as f64);
        let max_src = (src_side - 1) as f64;
        for dy in 0..grid_h {
            let sy = if grid_h == src_side {
                dy as f64
            } else if align_corners {
                if grid_h <= 1 {
                    0.0
                } else {
                    ((dy as f64) * max_src / ((grid_h - 1) as f64)).clamp(0.0, max_src)
                }
            } else {
                ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, max_src)
            };
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(src_side - 1);
            let wy = sy - (y0 as f64);
            for dx in 0..grid_w {
                let sx = if grid_w == src_side {
                    dx as f64
                } else if align_corners {
                    if grid_w <= 1 {
                        0.0
                    } else {
                        ((dx as f64) * max_src / ((grid_w - 1) as f64)).clamp(0.0, max_src)
                    }
                } else {
                    ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, max_src)
                };
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(src_side - 1);
                let wx = sx - (x0 as f64);

                let r00 = (y0 * src_side + x0) * hidden;
                let r01 = (y0 * src_side + x1) * hidden;
                let r10 = (y1 * src_side + x0) * hidden;
                let r11 = (y1 * src_side + x1) * hidden;
                let dst = (dy * grid_w + dx) * hidden;
                for c in 0..hidden {
                    let top = (pos_f32[r00 + c] as f64) * (1.0 - wx)
                        + (pos_f32[r01 + c] as f64) * wx;
                    let bot = (pos_f32[r10 + c] as f64) * (1.0 - wx)
                        + (pos_f32[r11 + c] as f64) * wx;
                    grid_row_major[dst + c] = (top * (1.0 - wy) + bot * wy) as f32;
                }
            }
        }
    } else {
        for idx in 0..num_patches {
            let src_row = (idx * num_pos) / num_patches;
            grid_row_major[idx * hidden..(idx + 1) * hidden]
                .copy_from_slice(&pos_f32[src_row * hidden..(src_row + 1) * hidden]);
        }
    }

    // 2. Permute row-major `[grid_h, grid_w, H]` into `(bh, bw, mh, mw)` spatial-merge-block order.
    if !grid_h.is_multiple_of(m) || !grid_w.is_multiple_of(m) {
        return Ok(grid_row_major);
    }
    let blocks_h = grid_h / m;
    let blocks_w = grid_w / m;
    let mut out = Vec::with_capacity(num_patches * hidden);
    for bh in 0..blocks_h {
        for bw in 0..blocks_w {
            for mh in 0..m {
                for mw in 0..m {
                    let py = bh * m + mh;
                    let px = bw * m + mw;
                    let src = (py * grid_w + px) * hidden;
                    out.extend_from_slice(&grid_row_major[src..src + hidden]);
                }
            }
        }
    }
    Ok(out)
}

/// Precompute 2D axial vision rotary embeddings `(cos, sin)` of shape `[num_patches, head_dim]`
/// matching `Qwen4MoeVisionRotaryEmbedding` (`half_angles = [h * inv_freq, w * inv_freq]`,
/// `cos = [cos(half_angles), cos(half_angles)]`, `sin = [sin(half_angles), sin(half_angles)]`)
/// in `(bh, bw, mh, mw)` spatial-merge-block patch order.
fn build_vision_axial_rope(
    grid_thw: (usize, usize, usize),
    merge: usize,
    head_dim: usize,
    theta: f64,
) -> InferResult<(Vec<f32>, Vec<f32>)> {
    let (grid_t, grid_h, grid_w) = grid_thw;
    let num_patches = grid_t
        .checked_mul(grid_h)
        .and_then(|v| v.checked_mul(grid_w))
        .ok_or_else(|| InferError::Shape("vision axial RoPE grid_thw overflow".into()))?;
    if head_dim < 4 || !head_dim.is_multiple_of(4) {
        return Err(InferError::Config(format!(
            "2D axial vision RoPE requires head_dim >= 4 and divisible by 4, got {head_dim}"
        )));
    }
    let spatial_dim = head_dim / 2;
    let freq_len = spatial_dim / 2;
    let inv_freq: Vec<f64> = (0..freq_len)
        .map(|i| 1.0 / theta.powf(((2 * i) as f64) / (spatial_dim as f64)))
        .collect();

    let m = merge.max(1);
    let mut coords: Vec<(usize, usize)> = Vec::with_capacity(grid_h * grid_w);
    if grid_h.is_multiple_of(m) && grid_w.is_multiple_of(m) {
        let blocks_h = grid_h / m;
        let blocks_w = grid_w / m;
        for bh in 0..blocks_h {
            for bw in 0..blocks_w {
                for mh in 0..m {
                    for mw in 0..m {
                        coords.push((bh * m + mh, bw * m + mw));
                    }
                }
            }
        }
    } else {
        for y in 0..grid_h {
            for x in 0..grid_w {
                coords.push((y, x));
            }
        }
    }

    let mut cos = vec![0.0f32; num_patches * head_dim];
    let mut sin = vec![0.0f32; num_patches * head_dim];
    for t in 0..grid_t {
        for (idx, &(h_coord, w_coord)) in coords.iter().enumerate() {
            let patch_idx = t * coords.len() + idx;
            let base = patch_idx * head_dim;
            let hf = h_coord as f64;
            let wf = w_coord as f64;
            for (i, &inv_f) in inv_freq.iter().enumerate() {
                let (sh, ch) = (hf * inv_f).sin_cos();
                let ch32 = ch as f32;
                let sh32 = sh as f32;
                cos[base + i] = ch32;
                cos[base + spatial_dim + i] = ch32;
                sin[base + i] = sh32;
                sin[base + spatial_dim + i] = sh32;

                let (sw, cw) = (wf * inv_f).sin_cos();
                let cw32 = cw as f32;
                let sw32 = sw as f32;
                cos[base + freq_len + i] = cw32;
                cos[base + spatial_dim + freq_len + i] = cw32;
                sin[base + freq_len + i] = sw32;
                sin[base + spatial_dim + freq_len + i] = sw32;
            }
        }
    }
    Ok((cos, sin))
}

/// Apply `(q * cos) + (rotate_half(q) * sin)` and `(k * cos) + (rotate_half(k) * sin)` in-place
/// for Qwen4-VL 2D axial vision RoPE (`q`, `k` layout `[n, num_heads * head_dim]`).
fn apply_vision_axial_rope(
    q: &mut [f32],
    k: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    n: usize,
    num_heads: usize,
    head_dim: usize,
) {
    let h = num_heads * head_dim;
    let half = head_dim / 2;
    for t in 0..n {
        let cs_base = t * head_dim;
        for head in 0..num_heads {
            let base = t * h + head * head_dim;
            for j in 0..half {
                let c0 = cos[cs_base + j] as f64;
                let s0 = sin[cs_base + j] as f64;
                let c1 = cos[cs_base + half + j] as f64;
                let s1 = sin[cs_base + half + j] as f64;

                let q0 = q[base + j] as f64;
                let q1 = q[base + half + j] as f64;
                q[base + j] = (q0 * c0 - q1 * s0) as f32;
                q[base + half + j] = (q1 * c1 + q0 * s1) as f32;

                let k0 = k[base + j] as f64;
                let k1 = k[base + half + j] as f64;
                k[base + j] = (k0 * c0 - k1 * s0) as f32;
                k[base + half + j] = (k1 * c1 + k0 * s1) as f32;
            }
        }
    }
}

fn has_linear(loader: &SafetensorsLoader, base: &str) -> bool {
    loader.contains(&format!("{base}.weight"))
        || loader.contains(&format!("{base}.qweight"))
        || loader.contains(&format!("{base}.weight_packed"))
        || loader.contains(&format!("{base}.blocks"))
}

/// Abramowitz & Stegun `7.1.26` rational approximation to `erf(x)` (max abs error `< 1.5e-7`).
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// Exact PyTorch `nn.GELU()`: `0.5 * x * (1 + erf(x / sqrt(2)))` (used by `Qwen4MoeVisionPatchMerger`).
fn gelu_exact(backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
    let vals = backend.download(x)?.to_f32_vec()?;
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let out: Vec<f32> = vals
        .into_iter()
        .map(|v| {
            let xf = v as f64;
            (0.5 * xf * (1.0 + erf_approx(xf * inv_sqrt2))) as f32
        })
        .collect();
    backend.upload(&HostTensor::from_f32(
        x.shape().to_vec(),
        &out,
        x.dtype(),
    )?)
}

/// Standard PyTorch/HF tanh-approximate GELU: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
fn gelu_tanh(backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
    let vals = backend.download(x)?.to_f32_vec()?;
    let sqrt_2_over_pi = (2.0f64 / std::f64::consts::PI).sqrt();
    let out: Vec<f32> = vals
        .into_iter()
        .map(|v| {
            let xf = v as f64;
            let inner = sqrt_2_over_pi * (xf + 0.044715 * xf * xf * xf);
            (0.5 * xf * (1.0 + inner.tanh())) as f32
        })
        .collect();
    backend.upload(&HostTensor::from_f32(
        x.shape().to_vec(),
        &out,
        x.dtype(),
    )?)
}

/// Non-causal (bidirectional) multi-head self-attention for ViT blocks (`qkv` & `proj` execute
/// natively on `OpBackend`, while optional 2D axial vision RoPE and bidirectional softmax run
/// in exact FP64 accumulation).
fn vision_bidirectional_attn(
    backend: &dyn OpBackend,
    block: &VisionBlock,
    x: &BackendTensor,
    rope: Option<(&[f32], &[f32])>,
) -> InferResult<BackendTensor> {
    let n = x.shape()[0];
    let h = block.num_heads * block.head_dim;
    let qkv = block.qkv.forward(backend, x)?;
    let (q_dev, k_dev, v_dev) = backend.split_qkv_columns(&qkv, n, h, h)?;

    let mut q = backend.download(&q_dev)?.to_f32_vec()?;
    let mut k = backend.download(&k_dev)?.to_f32_vec()?;
    let v = backend.download(&v_dev)?.to_f32_vec()?;

    let d = block.head_dim;
    let nh = block.num_heads;
    if let Some((cos, sin)) = rope {
        if cos.len() != n * d || sin.len() != n * d {
            return Err(InferError::Shape(format!(
                "vision axial RoPE cos/sin len ({}, {}) != expected n*head_dim ({})",
                cos.len(),
                sin.len(),
                n * d
            )));
        }
        apply_vision_axial_rope(&mut q, &mut k, cos, sin, n, nh, d);
    }
    let scale = 1.0f64 / (d as f64).sqrt();
    let mut out = vec![0.0f32; n * h];
    let mut scores = vec![0.0f64; n];

    for head in 0..nh {
        let h_off = head * d;
        for qi in 0..n {
            let q_base = qi * h + h_off;
            let mut max_s = f64::NEG_INFINITY;
            for (ki, slot) in scores.iter_mut().enumerate().take(n) {
                let k_base = ki * h + h_off;
                let mut dot = 0.0f64;
                for dim in 0..d {
                    dot += (q[q_base + dim] as f64) * (k[k_base + dim] as f64);
                }
                let s = dot * scale;
                *slot = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f64;
            for slot in &mut scores {
                *slot = (*slot - max_s).exp();
                sum_exp += *slot;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let o_base = qi * h + h_off;
            for dim in 0..d {
                let mut acc = 0.0f64;
                for (ki, &w) in scores.iter().enumerate().take(n) {
                    acc += (w * inv_sum) * (v[ki * h + h_off + dim] as f64);
                }
                out[o_base + dim] = acc as f32;
            }
        }
    }

    let attn_dev = backend.upload(&HostTensor::from_f32(
        vec![n, h],
        &out,
        backend.compute_dtype(),
    )?)?;
    block.proj.forward(backend, &attn_dev)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::weights::write_safetensors;

    /// Encode a synthetic RGB8 PNG in memory for deterministic unit tests.
    pub(crate) fn encode_test_png(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut buf, width as u32, height as u32);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(rgb).unwrap();
        }
        buf
    }

    fn det_tensor(shape: Vec<usize>, seed: u64, scale: f32) -> HostTensor {
        let n: usize = shape.iter().product();
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64)
                / ((1u64 << 53) as f64);
            vals.push(((u as f32) * 2.0 - 1.0) * scale);
        }
        HostTensor::from_f32(shape, &vals, DType::F32).unwrap()
    }

    #[test]
    fn decode_synthetic_png_and_data_url_roundtrip() {
        let w = 16usize;
        let h = 12usize;
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                rgb.push((x * 15) as u8);
                rgb.push((y * 20) as u8);
                rgb.push(((x + y) * 7) as u8);
            }
        }
        let png_bytes = encode_test_png(w, h, &rgb);
        let decoded = decode_image_bytes(&png_bytes).unwrap();
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);
        assert_eq!(decoded.rgb, rgb);

        let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
        let url = format!("data:image/png;base64,{b64}");
        let from_url = decode_data_url(&url).unwrap();
        assert_eq!(from_url, decoded);
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn patch_png_ihdr_dims(png: &mut [u8], width: u32, height: u32) {
        // PNG signature (8) + IHDR len (4) + "IHDR" (4) => width at 16..20, height at 20..24, CRC at 29..33
        png[16..20].copy_from_slice(&width.to_be_bytes());
        png[20..24].copy_from_slice(&height.to_be_bytes());
        let crc = crc32_ieee(&png[12..29]);
        png[29..33].copy_from_slice(&crc.to_be_bytes());
    }

    #[test]
    fn decode_rejects_corrupt_and_oversized_dos_inputs() {
        // Empty and unknown magic
        assert!(decode_image_bytes(&[]).is_err());
        assert!(decode_image_bytes(b"NOT_AN_IMAGE_123456").is_err());
        // Corrupt PNG / JPEG
        assert!(decode_image_bytes(&PNG_MAGIC).is_err());
        assert!(decode_image_bytes(&[0xFF, 0xD8, 0x00, 0x01]).is_err());
        // Oversized payload > MAX_IMAGE_BYTES rejected before decoding
        let big = vec![0u8; MAX_IMAGE_BYTES + 1];
        assert!(decode_image_bytes(&big)
            .unwrap_err()
            .to_string()
            .contains("MAX_IMAGE_BYTES"));
        // Invalid data URL formats & oversized data URL rejected BEFORE base64 decoding
        assert!(decode_data_url("https://example.com/a.png").is_err());
        assert!(decode_data_url("data:image/png;base64,!!!invalid!!!").is_err());
        let huge_b64 = format!(
            "data:image/png;base64,{}",
            "A".repeat((MAX_IMAGE_BYTES.div_ceil(3)) * 4 + 4)
        );
        assert!(decode_data_url(&huge_b64)
            .unwrap_err()
            .to_string()
            .contains("MAX_IMAGE_BYTES"));

        // Valid-CRC PNG dimension bomb (width=5000 > MAX_IMAGE_DIM) rejected BEFORE pixel allocation!
        let mut dim_bomb = encode_test_png(4, 4, &[128u8; 4 * 4 * 3]);
        patch_png_ihdr_dims(&mut dim_bomb, 5000, 4);
        assert!(decode_image_bytes(&dim_bomb)
            .unwrap_err()
            .to_string()
            .contains("MAX_IMAGE_DIM"));

        // Valid-CRC PNG pixel-count bomb (2049x2049 > MAX_IMAGE_PIXELS) rejected BEFORE pixel allocation!
        let mut px_bomb = encode_test_png(4, 4, &[128u8; 4 * 4 * 3]);
        patch_png_ihdr_dims(&mut px_bomb, 2049, 2049);
        assert!(decode_image_bytes(&px_bomb)
            .unwrap_err()
            .to_string()
            .contains("MAX_IMAGE_PIXELS"));
    }

    #[test]
    fn preprocess_patches_smart_resize_preserves_alignment() {
        let img = DecodedImage {
            width: 100,
            height: 55,
            rgb: vec![127u8; 100 * 55 * 3],
        };
        // factor = patch_size(8) * spatial_merge_size(2) = 16
        let prep = preprocess_patches(&img, 8, 2, 64).unwrap();
        assert!(prep.resized_width <= 64 && prep.resized_height <= 64);
        assert_eq!(prep.resized_width % 16, 0);
        assert_eq!(prep.resized_height % 16, 0);
        assert_eq!(prep.grid_thw.0, 1);
        assert_eq!(prep.grid_thw.1, prep.resized_height / 8);
        assert_eq!(prep.grid_thw.2, prep.resized_width / 8);
        assert_eq!(prep.grid_thw.1 % 2, 0);
        assert_eq!(prep.grid_thw.2 % 2, 0);
        assert_eq!(
            prep.patches.shape,
            vec![prep.grid_thw.1 * prep.grid_thw.2, 3 * 8 * 8]
        );
        assert_eq!(
            prep.merged_tokens(2),
            (prep.grid_thw.1 / 2) * (prep.grid_thw.2 / 2)
        );
    }

    #[test]
    fn build_multimodal_mrope_positions_exact_3d_coords() {
        // Sequence: [text(10), text(11), IMG x 6 (grid 1x2x3), text(12), IMG x 4 (grid 1x2x2), text(13)]
        let img_tok = 999u32;
        let tokens = vec![
            10, 11, img_tok, img_tok, img_tok, img_tok, img_tok, img_tok, 12, img_tok, img_tok,
            img_tok, img_tok, 13,
        ];
        let (pos, next_pos) =
            build_multimodal_mrope_positions(&tokens, img_tok, &[(1, 2, 3), (1, 2, 2)], 0).unwrap();
        let expected: Vec<[usize; 3]> = vec![
            [0, 0, 0],
            [1, 1, 1],
            // Image 0 (1x2x3) starting at pos=2 -> max dim = 3 -> next pos = 5
            [2, 2, 2],
            [2, 2, 3],
            [2, 2, 4],
            [2, 3, 2],
            [2, 3, 3],
            [2, 3, 4],
            // Text at pos=5 -> next pos = 6
            [5, 5, 5],
            // Image 1 (1x2x2) starting at pos=6 -> max dim = 2 -> next pos = 8
            [6, 6, 6],
            [6, 6, 7],
            [6, 7, 6],
            [6, 7, 7],
            // Trailing text at pos=8 -> next pos = 9
            [8, 8, 8],
        ];
        assert_eq!(pos, expected);
        assert_eq!(next_pos, 9);

        // Non-zero start_pos (multi-turn multimodal continuation) shifts all coordinates by start_pos!
        let (pos_s10, next_s10) =
            build_multimodal_mrope_positions(&tokens, img_tok, &[(1, 2, 3), (1, 2, 2)], 10)
                .unwrap();
        assert_eq!(next_s10, 19);
        for (a, b) in pos_s10.iter().zip(expected.iter()) {
            assert_eq!(*a, [b[0] + 10, b[1] + 10, b[2] + 10]);
        }

        // Mismatched span length or missing grid must error cleanly
        assert!(build_multimodal_mrope_positions(&tokens, img_tok, &[(1, 2, 3)], 0).is_err());
        assert!(
            build_multimodal_mrope_positions(&tokens, img_tok, &[(1, 2, 2), (1, 2, 2)], 0).is_err()
        );
    }

    #[test]
    fn vision_encoder_end_to_end_forward_shapes_and_finite() {
        let dir = std::env::temp_dir().join(format!("velta_vit_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let v_h = 16usize;
        let v_inter = 32usize;
        let v_heads = 4usize;
        let patch = 4usize;
        let merge = 2usize;
        let out_h = 24usize;
        let patch_dim = 3 * patch * patch;

        let cfg_json = format!(
            r#"{{
            "model_type": "qwen4_moe",
            "vocab_size": 32,
            "hidden_size": {out_h},
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 6,
            "vision_config": {{
                "depth": 2,
                "hidden_size": {v_h},
                "intermediate_size": {v_inter},
                "num_heads": {v_heads},
                "patch_size": {patch},
                "spatial_merge_size": {merge},
                "out_hidden_size": {out_h},
                "in_channels": 3,
                "image_token_id": 31
            }}
        }}"#
        );
        let cfg = ModelConfig::from_json_str(&cfg_json).unwrap();

        let ones = |n: usize| HostTensor::from_f32(vec![n], &vec![1.0f32; n], DType::F32).unwrap();
        let mut owned: Vec<(String, HostTensor)> = vec![
            (
                "model.visual.patch_embed.proj.weight".into(),
                det_tensor(vec![v_h, 3, patch, patch], 1, 0.2),
            ),
            (
                "model.visual.pos_embed.weight".into(),
                det_tensor(vec![16, v_h], 2, 0.1),
            ),
        ];
        for i in 0..2 {
            let b = (i as u64 + 1) * 50;
            owned.push((format!("model.visual.blocks.{i}.norm1.weight"), ones(v_h)));
            owned.push((
                format!("model.visual.blocks.{i}.attn.qkv.weight"),
                det_tensor(vec![3 * v_h, v_h], b + 1, 0.2),
            ));
            owned.push((
                format!("model.visual.blocks.{i}.attn.proj.weight"),
                det_tensor(vec![v_h, v_h], b + 2, 0.2),
            ));
            owned.push((format!("model.visual.blocks.{i}.norm2.weight"), ones(v_h)));
            owned.push((
                format!("model.visual.blocks.{i}.mlp.linear_fc1.weight"),
                det_tensor(vec![v_inter, v_h], b + 3, 0.2),
            ));
            owned.push((
                format!("model.visual.blocks.{i}.mlp.linear_fc2.weight"),
                det_tensor(vec![v_h, v_inter], b + 4, 0.2),
            ));
        }
        let merged_dim = merge * merge * v_h;
        owned.push(("model.visual.merger.norm.weight".into(), ones(v_h)));
        owned.push((
            "model.visual.merger.linear_fc1.weight".into(),
            det_tensor(vec![merged_dim, merged_dim], 300, 0.2),
        ));
        owned.push((
            "model.visual.merger.linear_fc2.weight".into(),
            det_tensor(vec![out_h, merged_dim], 301, 0.2),
        ));

        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

        let backend = CpuMockBackend::new(DType::F32);
        let mut loader = SafetensorsLoader::open(&dir).unwrap();
        let enc = VisionEncoder::try_load(&mut loader, &cfg, &backend, &QuantConfig::default(), None, None)
            .unwrap()
            .expect("vision encoder loaded");

        // 16x16 image with patch=4, merge=2 => grid (1, 4, 4) = 16 patches => 4 merged tokens!
        assert_eq!(patch_dim, 48);
        let rgb: Vec<u8> = (0..16 * 16 * 3).map(|i| ((i * 19) % 256) as u8).collect();
        let png_bytes = encode_test_png(16, 16, &rgb);
        let img = decode_image_bytes(&png_bytes).unwrap();

        let (vis_emb, merged_grid) = enc.encode_image(&backend, &img).unwrap();
        assert_eq!(merged_grid, (1, 2, 2));
        assert_eq!(vis_emb.shape(), &[4, out_h]);
        let vals = backend.download(&vis_emb).unwrap().to_f32_vec().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(vals.iter().any(|&v| v.abs() > 1e-4));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vision_layernorm_mean_subtraction_and_2d_pos_embed_spatial_alignment() {
        let b = CpuMockBackend::new(DType::F32);

        // 1. True mean-centered LayerNorm (bias = Some) MUST be shift-invariant: LN(x + 100) == LN(x)!
        let w = HostTensor::from_f32(vec![4], &[1.2, 0.8, 1.5, 0.5], DType::F32).unwrap();
        let ln = VisionNorm {
            rms: RmsNorm::from_host(&b, &w, 1e-6, false).unwrap(),
            weight_f32: vec![1.2, 0.8, 1.5, 0.5],
            bias_f32: Some(vec![0.1, -0.2, 0.3, -0.4]),
            eps: 1e-6,
        };
        let x1 = b
            .upload(&HostTensor::from_f32(vec![2, 4], &[1.0, 2.0, 3.0, 4.0, -2.0, 0.0, 2.0, 4.0], DType::F32).unwrap())
            .unwrap();
        let x2 = b
            .upload(&HostTensor::from_f32(vec![2, 4], &[101.0, 102.0, 103.0, 104.0, 98.0, 100.0, 102.0, 104.0], DType::F32).unwrap())
            .unwrap();
        let y1 = b.download(&ln.forward(&b, &x1).unwrap()).unwrap().to_f32_vec().unwrap();
        let y2 = b.download(&ln.forward(&b, &x2).unwrap()).unwrap().to_f32_vec().unwrap();
        for (a, c) in y1.iter().zip(y2.iter()) {
            assert!((a - c).abs() < 1e-4, "LayerNorm must be shift-invariant: {a} vs {c}");
        }
        // Verify exact analytical LayerNorm value on row 0 ([1, 2, 3, 4], mean=2.5, var=1.25):
        let inv_std = 1.0f64 / (1.25 + 1e-6f64).sqrt();
        let expected_0 = ((1.0 - 2.5) * inv_std * 1.2 + 0.1) as f32;
        assert!((y1[0] - expected_0).abs() < 1e-5);

        // 2. 2D pos_embed permutation into (bh, bw, mh, mw) spatial-merge-block order:
        // Encode each row-major (y, x) in a 4x4 grid with distinct coordinate tag `[y as f32, x as f32]`.
        let mut pos_4x4 = Vec::with_capacity(16 * 2);
        for y in 0..4usize {
            for x in 0..4usize {
                pos_4x4.push(y as f32);
                pos_4x4.push(x as f32);
            }
        }
        let permuted = interpolate_and_permute_pos_embed(&pos_4x4, 16, 2, 4, 4, 2, false).unwrap();
        // Block (bh=0, bw=0) => (0,0), (0,1), (1,0), (1,1)
        // Block (bh=0, bw=1) => (0,2), (0,3), (1,2), (1,3)
        // Block (bh=1, bw=0) => (2,0), (2,1), (3,0), (3,1)
        // Block (bh=1, bw=1) => (2,2), (2,3), (3,2), (3,3)
        let expected_coords: &[(f32, f32)] = &[
            (0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0),
            (0.0, 2.0), (0.0, 3.0), (1.0, 2.0), (1.0, 3.0),
            (2.0, 0.0), (2.0, 1.0), (3.0, 0.0), (3.0, 1.0),
            (2.0, 2.0), (2.0, 3.0), (3.0, 2.0), (3.0, 3.0),
        ];
        for (i, &(ey, ex)) in expected_coords.iter().enumerate() {
            assert_eq!(permuted[i * 2], ey, "patch {i} y mismatch");
            assert_eq!(permuted[i * 2 + 1], ex, "patch {i} x mismatch");
        }

        // 3. 2D bilinear upsampling 2x2 -> 4x4 preserves corner monotonicity and spatial-merge ordering!
        let pos_2x2 = vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let up = interpolate_and_permute_pos_embed(&pos_2x2, 4, 2, 4, 4, 2, false).unwrap();
        assert_eq!(up.len(), 16 * 2);
        // Top-left corner (bh=0, bw=0, mh=0, mw=0) == (0, 0)
        assert_eq!((up[0], up[1]), (0.0, 0.0));
        // Bottom-right corner (last patch: bh=1, bw=1, mh=1, mw=1) == (1, 1)
        assert_eq!((up[30], up[31]), (1.0, 1.0));
        // Top-right corner (bh=0, bw=1, mh=0, mw=1 => patch index 5) == (0, 1)
        assert_eq!((up[5 * 2], up[5 * 2 + 1]), (0.0, 1.0));
        // Bottom-left corner (bh=1, bw=0, mh=1, mw=0 => patch index 10) == (1, 0)
        assert_eq!((up[10 * 2], up[10 * 2 + 1]), (1.0, 0.0));

        // 4. Standard tanh GELU matches exact analytical value at x = 1.0 (~0.841192)
        let gx = b.upload(&HostTensor::from_f32(vec![2], &[1.0, -1.0], DType::F32).unwrap()).unwrap();
        let gy = b.download(&gelu_tanh(&b, &gx).unwrap()).unwrap().to_f32_vec().unwrap();
        assert!((gy[0] - 0.841_192).abs() < 1e-5, "gelu_tanh(1.0)={}", gy[0]);
        assert!((gy[1] - (-0.158_808)).abs() < 1e-5, "gelu_tanh(-1.0)={}", gy[1]);
    }

    #[test]
    fn vision_2d_axial_rope_align_corners_exact_gelu_and_qwen4_norm() {
        let b = CpuMockBackend::new(DType::F32);

        // 1. 2D axial vision RoPE matches `Qwen4MoeVisionRotaryEmbedding` verbatim
        // head_dim=8 => spatial_dim=4, freq_len=2, inv_freq=[1.0, 10000^(-2/4)=0.01]
        let (cos, sin) = build_vision_axial_rope((1, 4, 4), 2, 8, 10_000.0).unwrap();
        assert_eq!(cos.len(), 16 * 8);
        assert_eq!(sin.len(), 16 * 8);
        // Patch 0: (h=0, w=0) => cos=1, sin=0
        for (&c, &s) in cos.iter().zip(sin.iter()).take(8) {
            assert!((c - 1.0).abs() < 1e-6);
            assert!(s.abs() < 1e-6);
        }
        // Patch 5: (bh=0, bw=1, mh=0, mw=1) => (h=0, w=3) => half_angles=[0, 0, 3.0, 0.03]
        let p5 = 5 * 8;
        let expected_p5_angles = [0.0f64, 0.0, 3.0, 0.03, 0.0, 0.0, 3.0, 0.03];
        for (d, &ang) in expected_p5_angles.iter().enumerate() {
            assert!((cos[p5 + d] as f64 - ang.cos()).abs() < 1e-6);
            assert!((sin[p5 + d] as f64 - ang.sin()).abs() < 1e-6);
        }
        // Patch 10: (bh=1, bw=0, mh=1, mw=0) => (h=3, w=0) => half_angles=[3.0, 0.03, 0, 0]
        let p10 = 10 * 8;
        let expected_p10_angles = [3.0f64, 0.03, 0.0, 0.0, 3.0, 0.03, 0.0, 0.0];
        for (d, &ang) in expected_p10_angles.iter().enumerate() {
            assert!((cos[p10 + d] as f64 - ang.cos()).abs() < 1e-6);
            assert!((sin[p10 + d] as f64 - ang.sin()).abs() < 1e-6);
        }
        // Applying 2D axial RoPE preserves L2 norm and matches `(q * cos) + (rotate_half(q) * sin)`
        let q_orig: Vec<f32> = (0..16 * 8).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
        let k_orig: Vec<f32> = (0..16 * 8).map(|i| ((i % 11) as f32 - 5.0) * 0.3).collect();
        let mut q_rot = q_orig.clone();
        let mut k_rot = k_orig.clone();
        apply_vision_axial_rope(&mut q_rot, &mut k_rot, &cos, &sin, 16, 1, 8);
        // Patch 0 (h=0, w=0) stays strictly identical
        for (&qr, &qo) in q_rot.iter().zip(q_orig.iter()).take(8) {
            assert!((qr - qo).abs() < 1e-6);
        }
        for (&kr, &ko) in k_rot.iter().zip(k_orig.iter()).take(8) {
            assert!((kr - ko).abs() < 1e-6);
        }
        // Every patch preserves L2 norm and matches rotate_half formula
        for t in 0..16 {
            let base = t * 8;
            let n_before: f64 = q_orig[base..base + 8].iter().map(|&x| (x as f64) * (x as f64)).sum();
            let n_after: f64 = q_rot[base..base + 8].iter().map(|&x| (x as f64) * (x as f64)).sum();
            assert!((n_before - n_after).abs() < 1e-4, "RoPE norm drift at patch {t}");
            for j in 0..4 {
                let ref_lo = (q_orig[base + j] as f64) * (cos[base + j] as f64)
                    - (q_orig[base + 4 + j] as f64) * (sin[base + j] as f64);
                let ref_hi = (q_orig[base + 4 + j] as f64) * (cos[base + 4 + j] as f64)
                    + (q_orig[base + j] as f64) * (sin[base + 4 + j] as f64);
                assert!((q_rot[base + j] as f64 - ref_lo).abs() < 1e-5);
                assert!((q_rot[base + 4 + j] as f64 - ref_hi).abs() < 1e-5);
            }
        }

        // 2. `align_corners = true` bilinear upsampling 2x2 -> 4x4 produces exact 1/3 & 2/3 interior coords
        let pos_2x2 = vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let up_ac = interpolate_and_permute_pos_embed(&pos_2x2, 4, 2, 4, 4, 2, true).unwrap();
        // Patch 0: (0, 0) -> (0.0, 0.0)
        assert!(up_ac[0].abs() < 1e-6 && up_ac[1].abs() < 1e-6);
        // Patch 1: (dy=0, dx=1) -> (0.0, 1/3)
        assert!(up_ac[2].abs() < 1e-6 && (up_ac[3] - (1.0 / 3.0)).abs() < 1e-6);
        // Patch 3: (dy=1, dx=1) -> (1/3, 1/3) (distinct from align_corners=false's 0.25!)
        assert!((up_ac[6] - (1.0 / 3.0)).abs() < 1e-6 && (up_ac[7] - (1.0 / 3.0)).abs() < 1e-6);
        // Patch 12: (bh=1, bw=1, mh=0, mw=0 => dy=2, dx=2) -> (2/3, 2/3)
        assert!((up_ac[24] - (2.0 / 3.0)).abs() < 1e-6 && (up_ac[25] - (2.0 / 3.0)).abs() < 1e-6);
        // Patch 15: (dy=3, dx=3) -> (1.0, 1.0)
        assert!((up_ac[30] - 1.0).abs() < 1e-6 && (up_ac[31] - 1.0).abs() < 1e-6);

        // 3. Qwen4 `[0.5, 0.5, 0.5]` normalization maps RGB `[255, 128, 0]` -> `[+1.0, ~+0.00392, -1.0]`
        let mut rgb = Vec::with_capacity(8 * 8 * 3);
        for _ in 0..8 * 8 {
            rgb.extend_from_slice(&[255u8, 128u8, 0u8]);
        }
        let img = DecodedImage {
            width: 8,
            height: 8,
            rgb,
        };
        let prep = preprocess_patches_with_norm(&img, 4, 2, 64, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            .unwrap();
        let pvals = prep.patches.to_f32_vec().unwrap();
        // Patch 0 CHW layout: plane 0 (R) [0..16], plane 1 (G) [16..32], plane 2 (B) [32..48]
        assert!((pvals[0] - 1.0).abs() < 1e-5);
        assert!((pvals[16] - ((128.0 / 255.0 - 0.5) / 0.5)).abs() < 1e-5);
        assert!((pvals[32] - (-1.0)).abs() < 1e-5);

        // 4. Exact erf-based GELU (`nn.GELU()`) matches analytical values (`< 1e-6`)
        let gx = b
            .upload(&HostTensor::from_f32(vec![3], &[0.0, 1.0, -1.0], DType::F32).unwrap())
            .unwrap();
        let gy = b
            .download(&gelu_exact(&b, &gx).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(gy[0].abs() < 1e-6);
        assert!((gy[1] - 0.841_344_7).abs() < 1e-5, "gelu_exact(1.0)={}", gy[1]);
        assert!(
            (gy[2] - (-0.158_655_25)).abs() < 1e-5,
            "gelu_exact(-1.0)={}",
            gy[2]
        );
    }
}
