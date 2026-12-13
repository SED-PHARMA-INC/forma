//! Zero-dependency 2D PBR texture & Radiance HDRI environment map decoder and sampler.
//!
//! - Pure-Rust zero-dependency PNG decoder (RFC 1950 zlib + RFC 1951 DEFLATE + all 5 scanline
//!   filters + color types 0/2/3/4/6 + PLTE/tRNS + Adam7 interlace) works identically on Linux,
//!   Windows, macOS, and WebAssembly.
//! - On macOS, additionally supports JPEG, WebP, TIFF, and HEIF via system `ImageIO.framework`.
//! - Decodes Radiance `.hdr` (RGBE, both adaptive RLE and uncompressed) in pure Rust on all OSes.
//! - Provides exact bilinear texture & equirectangular HDRI sampling matching `pathtrace.metal`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

/// Decoded 2D RGBA8 PBR texture (stored in standard top-to-bottom scanline order; UV `(0, 0)` = top-left).
#[derive(Debug, Clone)]
pub struct Texture2D {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGBA8 (`width * height * 4` bytes), straight (non-premultiplied) alpha.
    pub rgba: Vec<u8>,
    /// True for color/albedo/emissive maps (sRGB -> linear on sample);
    /// False for normal, metallic-roughness, and occlusion data maps (linear).
    pub is_srgb: bool,
}

impl Texture2D {
    /// Sample bilinearly with UV wrapping (`fract`) matching `pathtrace.metal` bit-for-bit.
    #[inline]
    pub fn sample_bilinear(&self, uv: [f32; 2]) -> [f32; 4] {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 || self.rgba.len() < w * h * 4 {
            return [1.0, 1.0, 1.0, 1.0];
        }
        let u = uv[0].rem_euclid(1.0);
        let v = uv[1].rem_euclid(1.0);
        let fx = u * (w as f32) - 0.5;
        let fy = v * (h as f32) - 0.5;
        let ix0 = fx.floor() as isize;
        let iy0 = fy.floor() as isize;
        let tx = fx - (ix0 as f32);
        let ty = fy - (iy0 as f32);

        let x0 = ix0.rem_euclid(w as isize) as usize;
        let x1 = (x0 + 1) % w;
        let y0 = iy0.rem_euclid(h as isize) as usize;
        let y1 = (y0 + 1) % h;

        let load = |x: usize, y: usize| -> [f32; 4] {
            let off = (y * w + x) * 4;
            let r = self.rgba[off] as f32 * (1.0 / 255.0);
            let g = self.rgba[off + 1] as f32 * (1.0 / 255.0);
            let b = self.rgba[off + 2] as f32 * (1.0 / 255.0);
            let a = self.rgba[off + 3] as f32 * (1.0 / 255.0);
            if self.is_srgb {
                [srgb_to_lin_fast(r), srgb_to_lin_fast(g), srgb_to_lin_fast(b), a]
            } else {
                [r, g, b, a]
            }
        };

        let c00 = load(x0, y0);
        let c10 = load(x1, y0);
        let c01 = load(x0, y1);
        let c11 = load(x1, y1);

        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = top + (bot - top) * ty;
        }
        out
    }

    /// Fast alpha-only bilinear fetch for BVH alpha-cutout tests (zero sRGB math).
    #[inline]
    pub fn sample_alpha(&self, uv: [f32; 2]) -> f32 {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 || self.rgba.len() < w * h * 4 {
            return 1.0;
        }
        let u = uv[0].rem_euclid(1.0);
        let v = uv[1].rem_euclid(1.0);
        let fx = u * (w as f32) - 0.5;
        let fy = v * (h as f32) - 0.5;
        let ix0 = fx.floor() as isize;
        let iy0 = fy.floor() as isize;
        let tx = fx - (ix0 as f32);
        let ty = fy - (iy0 as f32);
        let x0 = ix0.rem_euclid(w as isize) as usize;
        let x1 = (x0 + 1) % w;
        let y0 = iy0.rem_euclid(h as isize) as usize;
        let y1 = (y0 + 1) % h;
        let a00 = self.rgba[(y0 * w + x0) * 4 + 3] as f32 * (1.0 / 255.0);
        let a10 = self.rgba[(y0 * w + x1) * 4 + 3] as f32 * (1.0 / 255.0);
        let a01 = self.rgba[(y1 * w + x0) * 4 + 3] as f32 * (1.0 / 255.0);
        let a11 = self.rgba[(y1 * w + x1) * 4 + 3] as f32 * (1.0 / 255.0);
        let top = a00 + (a10 - a00) * tx;
        let bot = a01 + (a11 - a01) * tx;
        top + (bot - top) * ty
    }
}

/// Fast accurate sRGB -> linear curve (max error < 0.001, identical to `pathtrace.metal`).
#[inline]
pub fn srgb_to_lin_fast(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    x * (x * (x * 0.305_306_02 + 0.682_171_1) + 0.012_522_878)
}

/// Linear HDR equirectangular sky environment map (Radiance `.hdr`).
#[derive(Debug, Clone)]
pub struct HdrEnvMap {
    pub width: u32,
    pub height: u32,
    /// Linear HDR `[r, g, b, 1.0]` pixels in top-to-bottom equirectangular order.
    pub pixels: Vec<[f32; 4]>,
}

impl HdrEnvMap {
    /// Sample equirectangular environment map for Z-up unit ray direction `rd`.
    #[inline]
    pub fn sample_dir(&self, rd: [f32; 3], rot_rad: f32, strength: f32) -> [f32; 3] {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 || self.pixels.len() < w * h {
            return [0.0, 0.0, 0.0];
        }
        let phi = rd[1].atan2(rd[0]) + rot_rad;
        let u = (phi * (0.5 / std::f32::consts::PI) + 0.5).rem_euclid(1.0);
        let v = (rd[2].clamp(-1.0, 1.0).acos() * (1.0 / std::f32::consts::PI)).clamp(0.0, 0.999_999);

        let fx = u * (w as f32) - 0.5;
        let fy = v * (h as f32) - 0.5;
        let ix0 = fx.floor() as isize;
        let iy0 = fy.floor() as isize;
        let tx = fx - (ix0 as f32);
        let ty = fy - (iy0 as f32);

        let x0 = ix0.rem_euclid(w as isize) as usize;
        let x1 = (x0 + 1) % w;
        let y0 = iy0.clamp(0, (h - 1) as isize) as usize;
        let y1 = (y0 + 1).min(h - 1);

        let c00 = self.pixels[y0 * w + x0];
        let c10 = self.pixels[y0 * w + x1];
        let c01 = self.pixels[y1 * w + x0];
        let c11 = self.pixels[y1 * w + x1];

        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = (top + (bot - top) * ty) * strength;
        }
        out
    }
}

/// Decode encoded image bytes (PNG, JPEG, WebP, TIFF, HEIF) into RGBA8 `Texture2D`.
/// Automatically downscales textures larger than `max_dim` (when `max_dim > 0`) to keep GPU budgets tight.
#[cfg(target_os = "macos")]
pub fn decode_image_bytes(bytes: &[u8], is_srgb: bool, max_dim: u32) -> Result<Texture2D, String> {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    #[link(name = "ImageIO", kind = "framework")]
    #[link(name = "CoreGraphics", kind = "framework")]
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFDataCreate(allocator: *const c_void, bytes: *const u8, length: isize) -> *const c_void;
        fn CFRelease(cf: *const c_void);
        fn CGImageSourceCreateWithData(data: *const c_void, options: *const c_void) -> *const c_void;
        fn CGImageSourceCreateImageAtIndex(
            isrc: *const c_void,
            index: usize,
            options: *const c_void,
        ) -> *const c_void;
        fn CGImageGetWidth(image: *const c_void) -> usize;
        fn CGImageGetHeight(image: *const c_void) -> usize;
        fn CGImageRelease(image: *const c_void);
        fn CGColorSpaceCreateDeviceRGB() -> *const c_void;
        fn CGColorSpaceRelease(space: *const c_void);
        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits_per_component: usize,
            bytes_per_row: usize,
            space: *const c_void,
            bitmap_info: u32,
        ) -> *const c_void;
        fn CGContextSetInterpolationQuality(c: *const c_void, quality: i32);
        fn CGContextDrawImage(c: *const c_void, rect: CGRect, image: *const c_void);
        fn CGContextRelease(c: *const c_void);
    }

    if bytes.is_empty() {
        return Err("empty image buffer".into());
    }

    unsafe {
        let cf_data = CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize);
        if cf_data.is_null() {
            return Err("CFDataCreate failed".into());
        }
        let img_src = CGImageSourceCreateWithData(cf_data, std::ptr::null());
        CFRelease(cf_data);
        if img_src.is_null() {
            return Err("CGImageSourceCreateWithData failed (unsupported or corrupt image)".into());
        }
        let cg_img = CGImageSourceCreateImageAtIndex(img_src, 0, std::ptr::null());
        CFRelease(img_src);
        if cg_img.is_null() {
            return Err("CGImageSourceCreateImageAtIndex failed".into());
        }

        let src_w = CGImageGetWidth(cg_img);
        let src_h = CGImageGetHeight(cg_img);
        if src_w == 0 || src_h == 0 {
            CGImageRelease(cg_img);
            return Err("decoded image has zero dimension".into());
        }

        let (dst_w, dst_h) = if max_dim > 0 && (src_w > max_dim as usize || src_h > max_dim as usize) {
            let scale = (max_dim as f64) / (src_w.max(src_h) as f64);
            (
                ((src_w as f64 * scale).round() as usize).max(1),
                ((src_h as f64 * scale).round() as usize).max(1),
            )
        } else {
            (src_w, src_h)
        };

        let mut rgba = vec![0u8; dst_w * dst_h * 4];
        let cs = CGColorSpaceCreateDeviceRGB();
        if cs.is_null() {
            CGImageRelease(cg_img);
            return Err("CGColorSpaceCreateDeviceRGB failed".into());
        }
        // kCGImageAlphaPremultipliedLast (1) | kCGBitmapByteOrder32Big (4 << 12 = 0x4000)
        // Byte order in memory: [R, G, B, A], top scanline first.
        const BITMAP_INFO: u32 = 1 | (4 << 12);
        let ctx = CGBitmapContextCreate(
            rgba.as_mut_ptr() as *mut c_void,
            dst_w,
            dst_h,
            8,
            dst_w * 4,
            cs,
            BITMAP_INFO,
        );
        CGColorSpaceRelease(cs);
        if ctx.is_null() {
            CGImageRelease(cg_img);
            return Err("CGBitmapContextCreate failed".into());
        }
        // kCGInterpolationHigh = 3
        CGContextSetInterpolationQuality(ctx, 3);
        let rect = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: dst_w as f64,
                height: dst_h as f64,
            },
        };
        CGContextDrawImage(ctx, rect, cg_img);
        CGContextRelease(ctx);
        CGImageRelease(cg_img);

        // Un-premultiply partial-alpha pixels so alpha-cutout textures keep crisp RGB colors at edges!
        for px in rgba.chunks_exact_mut(4) {
            let a = px[3];
            if a > 0 && a < 255 {
                let inv = 255.0f32 / (a as f32);
                px[0] = ((px[0] as f32) * inv).round().min(255.0) as u8;
                px[1] = ((px[1] as f32) * inv).round().min(255.0) as u8;
                px[2] = ((px[2] as f32) * inv).round().min(255.0) as u8;
            }
        }

        Ok(Texture2D {
            width: dst_w as u32,
            height: dst_h as u32,
            rgba,
            is_srgb,
        })
    }
}

#[cfg(not(target_os = "macos"))]
pub fn decode_image_bytes(bytes: &[u8], is_srgb: bool, max_dim: u32) -> Result<Texture2D, String> {
    if bytes.starts_with(&PNG_SIGNATURE) {
        return decode_png_bytes(bytes, is_srgb, max_dim);
    }
    Err("cross-platform pure-Rust decoder supports PNG textures (JPEG/WebP/HEIF require macOS ImageIO)".into())
}

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Pure-Rust zero-dependency PNG decoder (RFC 1950 zlib + RFC 1951 DEFLATE + PNG 1.2).
///
/// Supports color types 0 (Gray), 2 (RGB), 3 (Indexed/PLTE), 4 (Gray+Alpha), and 6 (RGBA),
/// bit depths 1/2/4/8/16, `tRNS` transparency, all 5 scanline filters (None/Sub/Up/Average/Paeth),
/// non-interlaced and Adam7 interlaced streams, and premultiplied-safe downscaling to `max_dim`.
pub fn decode_png_bytes(bytes: &[u8], is_srgb: bool, max_dim: u32) -> Result<Texture2D, String> {
    if bytes.len() < 33 || !bytes.starts_with(&PNG_SIGNATURE) {
        return Err("invalid PNG signature".into());
    }

    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut saw_ihdr = false;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.checked_add(len).ok_or_else(|| "PNG chunk length overflow".to_string())?;
        let next_pos = data_end.checked_add(4).ok_or_else(|| "PNG chunk CRC overflow".to_string())?;
        if next_pos > bytes.len() {
            return Err("truncated PNG chunk".into());
        }
        let data = &bytes[data_start..data_end];
        pos = next_pos;

        match ctype {
            b"IHDR" => {
                if len != 13 {
                    return Err("PNG IHDR chunk must be 13 bytes".into());
                }
                width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                bit_depth = data[8];
                color_type = data[9];
                let compression = data[10];
                let filter_method = data[11];
                interlace = data[12];
                if width == 0 || height == 0 || width > 16384 || height > 16384 {
                    return Err(format!("PNG dimensions out of bounds ({width}x{height})"));
                }
                if compression != 0 || filter_method != 0 {
                    return Err(format!("unsupported PNG compression/filter ({compression}/{filter_method})"));
                }
                if interlace > 1 {
                    return Err(format!("unsupported PNG interlace method {interlace}"));
                }
                saw_ihdr = true;
            }
            b"PLTE" => {
                if len % 3 != 0 || len > 768 {
                    return Err("invalid PNG PLTE chunk length".into());
                }
                palette.clear();
                for rgb in data.chunks_exact(3) {
                    palette.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"tRNS" => {
                trns.clear();
                trns.extend_from_slice(data);
            }
            b"IDAT" => {
                idat.extend_from_slice(data);
            }
            b"IEND" => break,
            _ => {}
        }
    }

    if !saw_ihdr {
        return Err("PNG missing IHDR chunk".into());
    }
    if idat.is_empty() {
        return Err("PNG missing IDAT chunk".into());
    }

    let channels: usize = match (color_type, bit_depth) {
        (0, 1 | 2 | 4 | 8 | 16) => 1,
        (2, 8 | 16) => 3,
        (3, 1 | 2 | 4 | 8) => 1,
        (4, 8 | 16) => 2,
        (6, 8 | 16) => 4,
        _ => return Err(format!("unsupported PNG color_type={color_type} bit_depth={bit_depth}")),
    };
    let bits_per_pixel = channels * (bit_depth as usize);
    let filter_bpp = (bits_per_pixel + 7) / 8;

    let max_raw_bytes: usize = if interlace == 0 {
        let row_bytes = ((width as usize) * bits_per_pixel + 7) / 8;
        (row_bytes + 1)
            .checked_mul(height as usize)
            .ok_or_else(|| "PNG raw buffer overflow".to_string())?
    } else {
        const X0: [usize; 7] = [0, 4, 0, 2, 0, 1, 0];
        const Y0: [usize; 7] = [0, 0, 4, 0, 2, 0, 1];
        const XS: [usize; 7] = [8, 8, 4, 4, 2, 2, 1];
        const YS: [usize; 7] = [8, 8, 8, 4, 4, 2, 2];
        let mut total = 0usize;
        for p in 0..7 {
            let pw = if (width as usize) > X0[p] {
                ((width as usize) - X0[p] + XS[p] - 1) / XS[p]
            } else {
                0
            };
            let ph = if (height as usize) > Y0[p] {
                ((height as usize) - Y0[p] + YS[p] - 1) / YS[p]
            } else {
                0
            };
            if pw > 0 && ph > 0 {
                let row_bytes = (pw * bits_per_pixel + 7) / 8;
                total = total
                    .checked_add((row_bytes + 1) * ph)
                    .ok_or_else(|| "PNG Adam7 buffer overflow".to_string())?;
            }
        }
        total
    };

    if max_raw_bytes > 256 * 1024 * 1024 {
        return Err(format!("PNG decompressed payload too large ({max_raw_bytes} bytes)"));
    }

    let inflated = inflate_zlib(&idat, max_raw_bytes)?;
    if inflated.len() < max_raw_bytes {
        return Err(format!(
            "PNG IDAT decompressed to {} bytes, expected at least {}",
            inflated.len(),
            max_raw_bytes
        ));
    }

    let w = width as usize;
    let h = height as usize;
    let mut rgba = vec![0u8; w * h * 4];

    if interlace == 0 {
        let row_bytes = (w * bits_per_pixel + 7) / 8;
        let mut prev = vec![0u8; row_bytes];
        let mut cur = vec![0u8; row_bytes];
        let mut off = 0usize;
        for y in 0..h {
            let filter = inflated[off];
            off += 1;
            png_unfilter_row(filter, &inflated[off..off + row_bytes], &prev, &mut cur, filter_bpp)?;
            off += row_bytes;
            png_expand_row_to_rgba(
                &cur,
                w,
                bit_depth,
                color_type,
                &palette,
                &trns,
                &mut rgba[y * w * 4..(y + 1) * w * 4],
            )?;
            std::mem::swap(&mut prev, &mut cur);
        }
    } else {
        const X0: [usize; 7] = [0, 4, 0, 2, 0, 1, 0];
        const Y0: [usize; 7] = [0, 0, 4, 0, 2, 0, 1];
        const XS: [usize; 7] = [8, 8, 4, 4, 2, 2, 1];
        const YS: [usize; 7] = [8, 8, 8, 4, 4, 2, 2];
        let mut off = 0usize;
        for p in 0..7 {
            let pw = if w > X0[p] { (w - X0[p] + XS[p] - 1) / XS[p] } else { 0 };
            let ph = if h > Y0[p] { (h - Y0[p] + YS[p] - 1) / YS[p] } else { 0 };
            if pw == 0 || ph == 0 {
                continue;
            }
            let row_bytes = (pw * bits_per_pixel + 7) / 8;
            let mut prev = vec![0u8; row_bytes];
            let mut cur = vec![0u8; row_bytes];
            let mut pass_rgba = vec![0u8; pw * 4];
            for py in 0..ph {
                let filter = inflated[off];
                off += 1;
                png_unfilter_row(filter, &inflated[off..off + row_bytes], &prev, &mut cur, filter_bpp)?;
                off += row_bytes;
                png_expand_row_to_rgba(&cur, pw, bit_depth, color_type, &palette, &trns, &mut pass_rgba)?;
                let dst_y = Y0[p] + py * YS[p];
                for px in 0..pw {
                    let dst_x = X0[p] + px * XS[p];
                    let dst_i = (dst_y * w + dst_x) * 4;
                    rgba[dst_i..dst_i + 4].copy_from_slice(&pass_rgba[px * 4..px * 4 + 4]);
                }
                std::mem::swap(&mut prev, &mut cur);
            }
        }
    }

    if max_dim > 0 && (width > max_dim || height > max_dim) {
        let scale = (max_dim as f64) / (width.max(height) as f64);
        let dst_w = ((width as f64 * scale).round() as usize).max(1);
        let dst_h = ((height as f64 * scale).round() as usize).max(1);
        let resized = downscale_rgba_premul(&rgba, w, h, dst_w, dst_h);
        return Ok(Texture2D {
            width: dst_w as u32,
            height: dst_h as u32,
            rgba: resized,
            is_srgb,
        });
    }

    Ok(Texture2D {
        width,
        height,
        rgba,
        is_srgb,
    })
}

fn png_paeth(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn png_unfilter_row(filter: u8, src: &[u8], prev: &[u8], dst: &mut [u8], bpp: usize) -> Result<(), String> {
    let n = src.len();
    match filter {
        0 => dst.copy_from_slice(src),
        1 => {
            for i in 0..n {
                let left = if i >= bpp { dst[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(left);
            }
        }
        2 => {
            for i in 0..n {
                dst[i] = src[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..n {
                let left = if i >= bpp { dst[i - bpp] as u16 } else { 0 };
                let up = prev[i] as u16;
                dst[i] = src[i].wrapping_add(((left + up) >> 1) as u8);
            }
        }
        4 => {
            for i in 0..n {
                let left = if i >= bpp { dst[i - bpp] } else { 0 };
                let up = prev[i];
                let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(png_paeth(left, up, up_left));
            }
        }
        _ => return Err(format!("invalid PNG scanline filter type {filter}")),
    }
    Ok(())
}

fn png_expand_row_to_rgba(
    row: &[u8],
    width: usize,
    bit_depth: u8,
    color_type: u8,
    palette: &[[u8; 3]],
    trns: &[u8],
    out: &mut [u8],
) -> Result<(), String> {
    let trns_gray16 = if color_type == 0 && trns.len() >= 2 {
        Some(u16::from_be_bytes([trns[0], trns[1]]))
    } else {
        None
    };
    let trns_rgb16 = if color_type == 2 && trns.len() >= 6 {
        Some([
            u16::from_be_bytes([trns[0], trns[1]]),
            u16::from_be_bytes([trns[2], trns[3]]),
            u16::from_be_bytes([trns[4], trns[5]]),
        ])
    } else {
        None
    };

    match (color_type, bit_depth) {
        (6, 8) => out.copy_from_slice(&row[..width * 4]),
        (6, 16) => {
            for x in 0..width {
                let s = x * 8;
                let d = x * 4;
                out[d] = row[s];
                out[d + 1] = row[s + 2];
                out[d + 2] = row[s + 4];
                out[d + 3] = row[s + 6];
            }
        }
        (2, 8) => {
            for x in 0..width {
                let s = x * 3;
                let d = x * 4;
                let (r, g, b) = (row[s], row[s + 1], row[s + 2]);
                let a = if trns_rgb16 == Some([r as u16, g as u16, b as u16]) { 0 } else { 255 };
                out[d..d + 4].copy_from_slice(&[r, g, b, a]);
            }
        }
        (2, 16) => {
            for x in 0..width {
                let s = x * 6;
                let d = x * 4;
                let r16 = u16::from_be_bytes([row[s], row[s + 1]]);
                let g16 = u16::from_be_bytes([row[s + 2], row[s + 3]]);
                let b16 = u16::from_be_bytes([row[s + 4], row[s + 5]]);
                let a = if trns_rgb16 == Some([r16, g16, b16]) { 0 } else { 255 };
                out[d..d + 4].copy_from_slice(&[(r16 >> 8) as u8, (g16 >> 8) as u8, (b16 >> 8) as u8, a]);
            }
        }
        (4, 8) => {
            for x in 0..width {
                let g = row[x * 2];
                let a = row[x * 2 + 1];
                let d = x * 4;
                out[d..d + 4].copy_from_slice(&[g, g, g, a]);
            }
        }
        (4, 16) => {
            for x in 0..width {
                let g = row[x * 4];
                let a = row[x * 4 + 2];
                let d = x * 4;
                out[d..d + 4].copy_from_slice(&[g, g, g, a]);
            }
        }
        (0, 8) => {
            for x in 0..width {
                let g = row[x];
                let a = if trns_gray16 == Some(g as u16) { 0 } else { 255 };
                let d = x * 4;
                out[d..d + 4].copy_from_slice(&[g, g, g, a]);
            }
        }
        (0, 16) => {
            for x in 0..width {
                let g16 = u16::from_be_bytes([row[x * 2], row[x * 2 + 1]]);
                let g = (g16 >> 8) as u8;
                let a = if trns_gray16 == Some(g16) { 0 } else { 255 };
                let d = x * 4;
                out[d..d + 4].copy_from_slice(&[g, g, g, a]);
            }
        }
        (0, 1 | 2 | 4) => {
            let max_val = (1u32 << bit_depth) - 1;
            let bd = bit_depth as usize;
            for x in 0..width {
                let bit_off = x * bd;
                let byte = row[bit_off / 8];
                let shift = 8 - bd - (bit_off % 8);
                let sample = ((byte >> shift) as u32) & max_val;
                let g = ((sample * 255 + max_val / 2) / max_val) as u8;
                let a = if trns_gray16 == Some(sample as u16) { 0 } else { 255 };
                let d = x * 4;
                out[d..d + 4].copy_from_slice(&[g, g, g, a]);
            }
        }
        (3, 1 | 2 | 4 | 8) => {
            if palette.is_empty() {
                return Err("PNG indexed image missing PLTE chunk".into());
            }
            let max_val = (1u32 << bit_depth) - 1;
            let bd = bit_depth as usize;
            for x in 0..width {
                let idx = if bd == 8 {
                    row[x] as usize
                } else {
                    let bit_off = x * bd;
                    let byte = row[bit_off / 8];
                    let shift = 8 - bd - (bit_off % 8);
                    (((byte >> shift) as u32) & max_val) as usize
                };
                let [r, g, b] = palette.get(idx).copied().unwrap_or([0, 0, 0]);
                let a = trns.get(idx).copied().unwrap_or(255);
                let d = x * 4;
                out[d..d + 4].copy_from_slice(&[r, g, b, a]);
            }
        }
        _ => return Err(format!("unsupported PNG format ({color_type}, {bit_depth})")),
    }
    Ok(())
}

/// Box-area downscale in premultiplied RGBA space, un-premultiplying back to straight alpha
/// so alpha-cutout decals preserve crisp non-darkened RGB edges.
fn downscale_rgba_premul(src: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * 4];
    let sx_scale = src_w as f64 / dst_w as f64;
    let sy_scale = src_h as f64 / dst_h as f64;
    for dy in 0..dst_h {
        let y0 = ((dy as f64 * sy_scale).floor() as usize).min(src_h - 1);
        let y1 = (((dy + 1) as f64 * sy_scale).ceil() as usize).clamp(y0 + 1, src_h);
        for dx in 0..dst_w {
            let x0 = ((dx as f64 * sx_scale).floor() as usize).min(src_w - 1);
            let x1 = (((dx + 1) as f64 * sx_scale).ceil() as usize).clamp(x0 + 1, src_w);
            let mut pr = 0.0f64;
            let mut pg = 0.0f64;
            let mut pb = 0.0f64;
            let mut pa = 0.0f64;
            let mut count = 0.0f64;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let i = (sy * src_w + sx) * 4;
                    let a = src[i + 3] as f64 * (1.0 / 255.0);
                    pr += (src[i] as f64) * a;
                    pg += (src[i + 1] as f64) * a;
                    pb += (src[i + 2] as f64) * a;
                    pa += a;
                    count += 1.0;
                }
            }
            let d = (dy * dst_w + dx) * 4;
            let alpha_avg = (pa / count).clamp(0.0, 1.0);
            if pa > 1e-6 {
                out[d] = (pr / pa).round().clamp(0.0, 255.0) as u8;
                out[d + 1] = (pg / pa).round().clamp(0.0, 255.0) as u8;
                out[d + 2] = (pb / pa).round().clamp(0.0, 255.0) as u8;
            }
            out[d + 3] = (alpha_avg * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust RFC 1950 (zlib) + RFC 1951 (DEFLATE) Inflater
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn ensure_bits(&mut self, n: u32) -> Result<(), String> {
        while self.bit_count < n {
            if self.byte_pos >= self.data.len() {
                return Err("unexpected EOF in DEFLATE stream".into());
            }
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_count & 7;
        self.bit_buf >>= drop;
        self.bit_count -= drop;
    }

    fn read_aligned_bytes(&mut self, dst: &mut [u8]) -> Result<(), String> {
        self.align_byte();
        let mut i = 0usize;
        while i < dst.len() && self.bit_count >= 8 {
            dst[i] = (self.bit_buf & 0xFF) as u8;
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            i += 1;
        }
        let rem = dst.len() - i;
        if self.byte_pos + rem > self.data.len() {
            return Err("unexpected EOF in stored DEFLATE block".into());
        }
        dst[i..].copy_from_slice(&self.data[self.byte_pos..self.byte_pos + rem]);
        self.byte_pos += rem;
        Ok(())
    }
}

struct HuffmanTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0usize;
        for &len in lengths {
            if len > 15 {
                return Err("DEFLATE Huffman code length > 15".into());
            }
            if len > 0 {
                counts[len as usize] += 1;
                max_bits = max_bits.max(len as usize);
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..=15 {
            offsets[bits] = total;
            total = total.checked_add(counts[bits]).ok_or_else(|| "Huffman table overflow".to_string())?;
        }
        // Validate non-oversubscribed code tree (allow single-symbol degenerate tables)
        if max_bits > 0 {
            let mut left: i32 = 1;
            for bits in 1..=max_bits {
                left = (left << 1) - (counts[bits] as i32);
                if left < 0 {
                    return Err("oversubscribed DEFLATE Huffman table".into());
                }
            }
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for len in 1..=15 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid DEFLATE Huffman code".into())
    }
}

fn inflate_zlib(zlib: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if zlib.len() < 6 {
        return Err("zlib stream too short".into());
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0F) != 8 {
        return Err(format!("unsupported zlib compression method {}", cmf & 0x0F));
    }
    if (((cmf as u16) << 8) | (flg as u16)) % 31 != 0 {
        return Err("invalid zlib header checksum".into());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if start >= zlib.len() {
        return Err("truncated zlib header".into());
    }

    let mut br = BitReader::new(&zlib[start..]);
    let mut out = Vec::with_capacity(max_out.min(4 * 1024 * 1024));

    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let mut hdr = [0u8; 4];
                br.read_aligned_bytes(&mut hdr)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                if (len ^ nlen) != 0xFFFF {
                    return Err("corrupt stored DEFLATE block length".into());
                }
                if out.len() + len > max_out {
                    return Err("DEFLATE output exceeds PNG size limit".into());
                }
                let old = out.len();
                out.resize(old + len, 0);
                br.read_aligned_bytes(&mut out[old..])?;
            }
            1 | 2 => {
                let (litlen_tree, dist_tree) = if btype == 1 {
                    let mut ll = [0u8; 288];
                    ll[0..144].fill(8);
                    ll[144..256].fill(9);
                    ll[256..280].fill(7);
                    ll[280..288].fill(8);
                    let dl = [5u8; 32];
                    (HuffmanTree::from_lengths(&ll)?, HuffmanTree::from_lengths(&dl)?)
                } else {
                    let hlit = (br.read_bits(5)? as usize) + 257;
                    let hdist = (br.read_bits(5)? as usize) + 1;
                    let hclen = (br.read_bits(4)? as usize) + 4;
                    if hlit > 286 || hdist > 30 {
                        return Err("invalid dynamic DEFLATE header counts".into());
                    }
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tree = HuffmanTree::from_lengths(&cl_lens)?;
                    let mut lengths = Vec::with_capacity(hlit + hdist);
                    while lengths.len() < hlit + hdist {
                        let sym = cl_tree.decode(&mut br)?;
                        match sym {
                            0..=15 => lengths.push(sym as u8),
                            16 => {
                                let prev = *lengths.last().ok_or_else(|| "DEFLATE repeat without prev".to_string())?;
                                let rep = (br.read_bits(2)? as usize) + 3;
                                lengths.resize((lengths.len() + rep).min(hlit + hdist), prev);
                            }
                            17 => {
                                let rep = (br.read_bits(3)? as usize) + 3;
                                lengths.resize((lengths.len() + rep).min(hlit + hdist), 0);
                            }
                            18 => {
                                let rep = (br.read_bits(7)? as usize) + 11;
                                lengths.resize((lengths.len() + rep).min(hlit + hdist), 0);
                            }
                            _ => return Err("invalid DEFLATE code-length symbol".into()),
                        }
                    }
                    (
                        HuffmanTree::from_lengths(&lengths[..hlit])?,
                        HuffmanTree::from_lengths(&lengths[hlit..hlit + hdist])?,
                    )
                };

                loop {
                    let sym = litlen_tree.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return Err("DEFLATE output exceeds PNG size limit".into());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] + (br.read_bits(LEN_EXTRA[li])? as usize);
                        let di = dist_tree.decode(&mut br)? as usize;
                        if di >= 30 {
                            return Err("invalid DEFLATE distance symbol".into());
                        }
                        let dist = DIST_BASE[di] + (br.read_bits(DIST_EXTRA[di])? as usize);
                        if dist == 0 || dist > out.len() {
                            return Err("DEFLATE back-reference out of range".into());
                        }
                        if out.len() + length > max_out {
                            return Err("DEFLATE output exceeds PNG size limit".into());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err(format!("invalid DEFLATE lit/len symbol {sym}"));
                    }
                }
            }
            _ => return Err("invalid DEFLATE block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }

    Ok(out)
}

/// Pure-Rust Radiance `.hdr` (RGBE) decoder supporting adaptive RLE and uncompressed scanlines.
pub fn decode_hdr_bytes(bytes: &[u8]) -> Result<HdrEnvMap, String> {
    if bytes.len() < 16 {
        return Err("HDR file too short".into());
    }
    // Parse ASCII header lines until empty line, then read resolution line ("-Y <H> +X <W>").
    let mut pos = 0usize;
    let mut saw_empty = false;
    while pos < bytes.len() {
        let start = pos;
        while pos < bytes.len() && bytes[pos] != b'\n' {
            pos += 1;
        }
        let line_end = if pos > start && bytes[pos - 1] == b'\r' {
            pos - 1
        } else {
            pos
        };
        let line = std::str::from_utf8(&bytes[start..line_end])
            .map_err(|_| "HDR header contains invalid UTF-8")?
            .trim();
        if pos < bytes.len() {
            pos += 1; // skip '\n'
        }
        if line.is_empty() {
            saw_empty = true;
            break;
        }
    }
    if !saw_empty || pos >= bytes.len() {
        return Err("HDR missing resolution line".into());
    }
    let res_start = pos;
    while pos < bytes.len() && bytes[pos] != b'\n' {
        pos += 1;
    }
    let res_end = if pos > res_start && bytes[pos - 1] == b'\r' {
        pos - 1
    } else {
        pos
    };
    let res_line = std::str::from_utf8(&bytes[res_start..res_end])
        .map_err(|_| "HDR resolution line invalid UTF-8")?
        .trim();
    if pos < bytes.len() {
        pos += 1;
    }

    let toks: Vec<&str> = res_line.split_whitespace().collect();
    if toks.len() < 4 {
        return Err(format!("HDR malformed resolution line: '{res_line}'"));
    }
    let flip_y = toks[0] == "+Y";
    let h: usize = toks[1].parse().map_err(|_| format!("HDR invalid height '{}'", toks[1]))?;
    let w: usize = toks[3].parse().map_err(|_| format!("HDR invalid width '{}'", toks[3]))?;
    if w == 0 || h == 0 || w > 16384 || h > 8192 {
        return Err(format!("HDR dimensions out of bounds ({w}x{h})"));
    }

    let mut pixels = vec![[0.0f32; 4]; w * h];
    let mut scanline = vec![0u8; w * 4];

    for y in 0..h {
        let dst_y = if flip_y { h - 1 - y } else { y };
        if pos + 4 > bytes.len() {
            return Err("HDR truncated scanline".into());
        }
        // Check for new-style adaptive RLE marker: [2, 2, w_hi, w_lo]
        let is_new_rle = bytes[pos] == 2
            && bytes[pos + 1] == 2
            && ((bytes[pos + 2] as usize) << 8 | (bytes[pos + 3] as usize)) == w
            && w >= 8
            && w <= 32767;

        if is_new_rle {
            pos += 4;
            // Read 4 separate RLE-encoded channels: R, G, B, E
            for ch in 0..4usize {
                let mut x = 0usize;
                while x < w {
                    if pos >= bytes.len() {
                        return Err("HDR truncated RLE stream".into());
                    }
                    let code = bytes[pos];
                    pos += 1;
                    if code > 128 {
                        let run = (code as usize) - 128;
                        if pos >= bytes.len() || x + run > w {
                            return Err("HDR corrupt RLE run".into());
                        }
                        let val = bytes[pos];
                        pos += 1;
                        for k in 0..run {
                            scanline[(x + k) * 4 + ch] = val;
                        }
                        x += run;
                    } else {
                        let count = code as usize;
                        if count == 0 || pos + count > bytes.len() || x + count > w {
                            return Err("HDR corrupt RLE literal".into());
                        }
                        for k in 0..count {
                            scanline[(x + k) * 4 + ch] = bytes[pos + k];
                        }
                        pos += count;
                        x += count;
                    }
                }
            }
        } else {
            // Uncompressed (or legacy RLE) RGBE pixels
            let mut x = 0usize;
            let mut rshift = 0u32;
            while x < w {
                if pos + 4 > bytes.len() {
                    return Err("HDR truncated raw scanline".into());
                }
                let r = bytes[pos];
                let g = bytes[pos + 1];
                let b = bytes[pos + 2];
                let e = bytes[pos + 3];
                pos += 4;
                if r == 1 && g == 1 && b == 1 {
                    if x == 0 {
                        return Err("HDR invalid legacy RLE at start".into());
                    }
                    let run = (e as usize) << rshift;
                    rshift += 8;
                    let prev = [
                        scanline[(x - 1) * 4],
                        scanline[(x - 1) * 4 + 1],
                        scanline[(x - 1) * 4 + 2],
                        scanline[(x - 1) * 4 + 3],
                    ];
                    for _ in 0..run {
                        if x >= w {
                            break;
                        }
                        scanline[x * 4..x * 4 + 4].copy_from_slice(&prev);
                        x += 1;
                    }
                } else {
                    scanline[x * 4] = r;
                    scanline[x * 4 + 1] = g;
                    scanline[x * 4 + 2] = b;
                    scanline[x * 4 + 3] = e;
                    x += 1;
                    rshift = 0;
                }
            }
        }

        let row_off = dst_y * w;
        for x in 0..w {
            let r = scanline[x * 4];
            let g = scanline[x * 4 + 1];
            let b = scanline[x * 4 + 2];
            let e = scanline[x * 4 + 3];
            if e == 0 {
                pixels[row_off + x] = [0.0, 0.0, 0.0, 1.0];
            } else {
                // Clamp peak radiance at 180.0 to preserve dazzling golden highlights without MC fireflies
                let scale = 2.0f32.powi((e as i32) - 128 - 8);
                let rf = ((r as f32 + 0.5) * scale).clamp(0.0, 180.0);
                let gf = ((g as f32 + 0.5) * scale).clamp(0.0, 180.0);
                let bf = ((b as f32 + 0.5) * scale).clamp(0.0, 180.0);
                pixels[row_off + x] = [rf, gf, bf, 1.0];
            }
        }
    }

    Ok(HdrEnvMap {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

type HdrCacheKey = (PathBuf, Option<SystemTime>, u64);

/// Load & cache a Radiance `.hdr` file (keyed by canonical path, mtime, and length for zero overhead across film frames).
pub fn load_hdr_cached(path: &Path) -> Result<Arc<HdrEnvMap>, String> {
    static CACHE: OnceLock<Mutex<HashMap<HdrCacheKey, Arc<HdrEnvMap>>>> = OnceLock::new();
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let meta = std::fs::metadata(&canon).map_err(|e| format!("read HDR {}: {e}", path.display()))?;
    let key = (canon.clone(), meta.modified().ok(), meta.len());

    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return Ok(Arc::clone(hit));
        }
    }
    let bytes = std::fs::read(&canon).map_err(|e| format!("read HDR {}: {e}", path.display()))?;
    let env = Arc::new(decode_hdr_bytes(&bytes)?);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 8 {
            guard.clear();
        }
        guard.insert(key, Arc::clone(&env));
    }
    Ok(env)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_rle_decode_roundtrip() {
        // Synthetic 8x2 Radiance HDR with adaptive RLE: row 0 = (1.0, 0.5, 0.25), row 1 = (2.0, 1.0, 0.5)
        let mut data = Vec::new();
        data.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 8\n");
        // Row 0: R=128, G=64, B=32, E=129 => 128.5 * 2^(-7) ~= 1.004
        for &(r, g, b, e) in &[(128u8, 64u8, 32u8, 129u8), (128u8, 64u8, 32u8, 130u8)] {
            data.extend_from_slice(&[2, 2, 0, 8]);
            for ch in [r, g, b, e] {
                data.push(128 + 8); // run of 8
                data.push(ch);
            }
        }
        let hdr = decode_hdr_bytes(&data).expect("decode synthetic HDR");
        assert_eq!(hdr.width, 8);
        assert_eq!(hdr.height, 2);
        assert!((hdr.pixels[0][0] - 1.0).abs() < 0.02);
        assert!((hdr.pixels[0][1] - 0.5).abs() < 0.02);
        assert!((hdr.pixels[8][0] - 2.0).abs() < 0.04);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_imageio_png_orientation_and_color() {
        // Encode a 2x2 PNG using Forma's own PNG encoder: top row RED (255,0,0), bottom row BLUE (0,0,255)
        let rgb = [
            255u8, 0, 0, 255, 0, 0,
            0, 0, 255, 0, 0, 255,
        ];
        let png = crate::render::encode_png_rgb(2, 2, &rgb);
        let tex = decode_image_bytes(&png, false, 0).expect("decode PNG via ImageIO");
        assert_eq!((tex.width, tex.height), (2, 2));
        // Row 0 (top, v=0) MUST be red; Row 1 (bottom, v=1) MUST be blue!
        assert!(tex.rgba[0] > 240 && tex.rgba[2] < 15, "top row should be red: {:?}", &tex.rgba[0..4]);
        assert!(tex.rgba[8] < 15 && tex.rgba[10] > 240, "bottom row should be blue: {:?}", &tex.rgba[8..12]);
        // Pure-Rust cross-platform decoder MUST match macOS ImageIO bit-for-bit on PNGs!
        let pr = decode_png_bytes(&png, false, 0).expect("decode PNG via pure Rust");
        assert_eq!((pr.width, pr.height), (2, 2));
        assert_eq!(pr.rgba, [255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255]);
    }

    /// Helper to assemble a valid stored-DEFLATE PNG with arbitrary color type, filters, and chunks.
    fn build_test_png(
        w: u32,
        h: u32,
        bit_depth: u8,
        color_type: u8,
        raw_scanlines: &[u8],
        extra_chunks: &[(&[u8; 4], &[u8])],
    ) -> Vec<u8> {
        fn push_chunk(dst: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
            dst.extend_from_slice(&(data.len() as u32).to_be_bytes());
            dst.extend_from_slice(tag);
            dst.extend_from_slice(data);
            // Simple CRC32
            let mut crc = 0xFFFF_FFFFu32;
            for &b in tag.iter().chain(data.iter()) {
                crc ^= b as u32;
                for _ in 0..8 {
                    crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
                }
            }
            dst.extend_from_slice(&(!crc).to_be_bytes());
        }
        let mut png = Vec::new();
        png.extend_from_slice(&PNG_SIGNATURE);
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[bit_depth, color_type, 0, 0, 0]);
        push_chunk(&mut png, b"IHDR", &ihdr);
        for (tag, data) in extra_chunks {
            push_chunk(&mut png, tag, data);
        }
        // Stored zlib block
        let mut zlib = vec![0x78u8, 0x01, 0x01];
        let len = raw_scanlines.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(raw_scanlines);
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in raw_scanlines {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    #[test]
    fn pure_rust_png_decodes_rgba_filters_alpha_mask_and_downscale() {
        // 4x4 RGBA8 image using filters 0(None), 1(Sub), 2(Up), 4(Paeth) with crisp transparent cutout
        let expected: [[u8; 4]; 16] = [
            // Row 0: opaque white left, transparent right
            [240, 240, 240, 255], [240, 240, 240, 255], [0, 0, 0, 0], [0, 0, 0, 0],
            // Row 1: opaque gold left, semi-transparent right
            [220, 180, 60, 255], [220, 180, 60, 255], [100, 120, 140, 128], [100, 120, 140, 128],
            // Row 2: same as Row 1
            [220, 180, 60, 255], [220, 180, 60, 255], [100, 120, 140, 128], [100, 120, 140, 128],
            // Row 3: gradient
            [10, 20, 30, 255], [40, 60, 80, 255], [90, 110, 130, 255], [200, 210, 220, 255],
        ];
        let row_bytes = |y: usize| -> Vec<u8> {
            expected[y * 4..(y + 1) * 4].iter().flat_map(|p| *p).collect()
        };
        let r0 = row_bytes(0);
        let r1 = row_bytes(1);
        let r2 = row_bytes(2);
        let r3 = row_bytes(3);
        let mut raw = Vec::new();
        // Row 0: filter 0 (None)
        raw.push(0);
        raw.extend_from_slice(&r0);
        // Row 1: filter 1 (Sub, bpp=4)
        raw.push(1);
        for i in 0..16 {
            let left = if i >= 4 { r1[i - 4] } else { 0 };
            raw.push(r1[i].wrapping_sub(left));
        }
        // Row 2: filter 2 (Up)
        raw.push(2);
        for i in 0..16 {
            raw.push(r2[i].wrapping_sub(r1[i]));
        }
        // Row 3: filter 4 (Paeth)
        raw.push(4);
        for i in 0..16 {
            let left = if i >= 4 { r3[i - 4] } else { 0 };
            let up = r2[i];
            let ul = if i >= 4 { r2[i - 4] } else { 0 };
            raw.push(r3[i].wrapping_sub(png_paeth(left, up, ul)));
        }

        let png = build_test_png(4, 4, 8, 6, &raw, &[]);
        let tex = decode_png_bytes(&png, true, 0).expect("decode RGBA PNG");
        assert_eq!((tex.width, tex.height), (4, 4));
        assert!(tex.is_srgb);
        let flat: Vec<u8> = expected.iter().flat_map(|p| *p).collect();
        assert_eq!(tex.rgba, flat);

        // Downscale 4x4 -> 2x2: top-left 2x2 averages opaque white + opaque gold; top-right averages alpha=0 and alpha=128
        let small = decode_png_bytes(&png, true, 2).expect("downscale RGBA PNG");
        assert_eq!((small.width, small.height), (2, 2));
        assert_eq!(small.rgba[3], 255); // top-left opaque
        // Top-right straight RGB must stay (100,120,140) without dark fringe from transparent neighbors!
        assert_eq!(&small.rgba[4..7], &[100, 120, 140]);
        assert!((small.rgba[7] as i32 - 64).abs() <= 1);
    }

    #[test]
    fn pure_rust_png_decodes_indexed_plte_trns_and_gray_alpha() {
        // Color type 3 (Indexed 8-bit) with 3 palette entries + tRNS alpha
        let plte = [255u8, 0, 0, 0, 255, 0, 0, 0, 255];
        let trns = [0u8, 128, 255];
        let raw = [0u8, 0, 1, 2]; // 3x1 row, filter=0
        let png = build_test_png(3, 1, 8, 3, &raw, &[(&*b"PLTE", &plte), (&*b"tRNS", &trns)]);
        let tex = decode_png_bytes(&png, true, 0).expect("decode indexed PNG");
        assert_eq!(tex.rgba, [255, 0, 0, 0, 0, 255, 0, 128, 0, 0, 255, 255]);

        // Color type 4 (Gray+Alpha 8-bit): 2x1
        let raw_ga = [0u8, 200, 0, 80, 255];
        let png_ga = build_test_png(2, 1, 8, 4, &raw_ga, &[]);
        let tex_ga = decode_png_bytes(&png_ga, false, 0).expect("decode GrayAlpha PNG");
        assert_eq!(tex_ga.rgba, [200, 200, 200, 0, 80, 80, 80, 255]);
    }
}
