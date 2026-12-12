//! Pure-Rust, zero-external-crate 3D asset importers (`.glb`, `.gltf`, `.obj`, `.stl`, `.step`, `.stp`).
//! Supports full glTF 2.0 PBR textures (baseColor, normal, metallicRoughness, occlusion, emissive),
//! ISO 10303-21 STEP B-Rep/faceted solids & assemblies, alpha-mask foliage cutout, custom vertex normals,
//! UV0, node hierarchies, and high-poly scans.

pub use crate::step_import::{detect_step_length_unit_meters, read_step_bytes};

use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use crate::texture::{decode_image_bytes, Texture2D};
use serde_json::Value;
use smallvec::SmallVec;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

const MAX_IMPORT_BYTES: usize = 512 * 1024 * 1024;
const MAX_IMPORT_FACES: usize = 3_000_000;
const MAX_TEXTURE_DIM: u32 = 2048;

fn ensure_outward_winding_if_closed(mesh: &mut PolyMesh) {
    let inv = crate::invariants::MeshInvariants::compute(mesh);
    if inv.boundary_edges == 0 && inv.signed_volume < 0.0 {
        mesh.flip_winding();
    }
}

fn weld_key(v: Vec3) -> (i64, i64, i64) {
    (
        (v.x * 1e5).round() as i64,
        (v.y * 1e5).round() as i64,
        (v.z * 1e5).round() as i64,
    )
}

/// Import a Wavefront `.obj` mesh from bytes (supports `v`, `f`, `v/vt/vn`, negative indices, n-gons).
pub fn read_obj_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("OBJ exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| format!("OBJ invalid UTF-8: {e}"))?;
    let mut raw_verts: Vec<Vec3> = Vec::new();
    let mut mesh = PolyMesh::new();
    let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::new();

    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let mut parts = l.split_whitespace();
        let Some(tag) = parts.next() else { continue };
        if tag == "v" {
            let x: f64 = parts.next().ok_or("OBJ v missing x")?.parse().map_err(|e| format!("OBJ v x: {e}"))?;
            let y: f64 = parts.next().ok_or("OBJ v missing y")?.parse().map_err(|e| format!("OBJ v y: {e}"))?;
            let z: f64 = parts.next().ok_or("OBJ v missing z")?.parse().map_err(|e| format!("OBJ v z: {e}"))?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("OBJ contains non-finite vertex coordinate".into());
            }
            raw_verts.push(Vec3::new(x, y, z));
        } else if tag == "f" {
            if mesh.faces.len() >= MAX_IMPORT_FACES {
                return Err(format!("OBJ exceeds max face budget ({MAX_IMPORT_FACES})"));
            }
            let mut face_verts: SmallVec<[usize; 4]> = SmallVec::new();
            for tok in parts {
                let idx_str = tok.split('/').next().unwrap_or("");
                if idx_str.is_empty() {
                    continue;
                }
                let raw_idx: isize = idx_str.parse().map_err(|e| format!("OBJ face index '{tok}': {e}"))?;
                let vi = if raw_idx > 0 {
                    (raw_idx - 1) as usize
                } else if raw_idx < 0 {
                    let abs = raw_idx.unsigned_abs();
                    if abs > raw_verts.len() {
                        return Err(format!("OBJ negative vertex index {raw_idx} out of range"));
                    }
                    raw_verts.len() - abs
                } else {
                    return Err("OBJ vertex index 0 is invalid".into());
                };
                if vi >= raw_verts.len() {
                    return Err(format!("OBJ vertex index {raw_idx} out of range"));
                }
                let p = raw_verts[vi];
                let mapped = *weld.entry(weld_key(p)).or_insert_with(|| mesh.add_vert(p));
                if face_verts.last().copied() != Some(mapped) {
                    face_verts.push(mapped);
                }
            }
            if face_verts.len() >= 3 && face_verts.first() == face_verts.last() {
                face_verts.pop();
            }
            if face_verts.len() >= 3 {
                mesh.add_face(face_verts, 0, Some("imported"));
            }
        }
    }
    if mesh.faces.is_empty() {
        return Err("OBJ contained no valid faces".into());
    }
    ensure_outward_winding_if_closed(&mut mesh);
    Ok(mesh)
}

/// Import a binary or ASCII `.stl` mesh from bytes with automatic vertex welding.
pub fn read_stl_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("STL exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    // Check binary STL exact length match
    if bytes.len() >= 84 {
        let n_tris = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if n_tris > 0 && n_tris <= MAX_IMPORT_FACES && 84 + n_tris * 50 == bytes.len() {
            let mut mesh = PolyMesh::new();
            let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(n_tris);
            for i in 0..n_tris {
                let base = 84 + i * 50 + 12; // skip normal (12 bytes)
                let mut tri = [0usize; 3];
                for k in 0..3 {
                    let off = base + k * 12;
                    let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as f64;
                    let y = f32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]) as f64;
                    let z = f32::from_le_bytes([bytes[off + 8], bytes[off + 9], bytes[off + 10], bytes[off + 11]]) as f64;
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err("STL contains non-finite vertex".into());
                    }
                    let p = Vec3::new(x, y, z);
                    tri[k] = *weld.entry(weld_key(p)).or_insert_with(|| mesh.add_vert(p));
                }
                if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                    mesh.add_face(SmallVec::from_slice(&tri), 0, Some("imported"));
                }
            }
            if mesh.faces.is_empty() {
                return Err("binary STL contained no valid triangles".into());
            }
            ensure_outward_winding_if_closed(&mut mesh);
            return Ok(mesh);
        }
    }

    // Fallback: ASCII STL
    let text = std::str::from_utf8(bytes).map_err(|_| "STL is neither valid binary nor UTF-8 ASCII".to_string())?;
    let mut mesh = PolyMesh::new();
    let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut cur: Vec<usize> = Vec::with_capacity(3);
    for line in text.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("vertex") {
            let mut nums = rest.split_whitespace();
            let x: f64 = nums.next().ok_or("ASCII STL vertex x")?.parse().map_err(|e| format!("STL x: {e}"))?;
            let y: f64 = nums.next().ok_or("ASCII STL vertex y")?.parse().map_err(|e| format!("STL y: {e}"))?;
            let z: f64 = nums.next().ok_or("ASCII STL vertex z")?.parse().map_err(|e| format!("STL z: {e}"))?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("ASCII STL contains non-finite vertex".into());
            }
            let p = Vec3::new(x, y, z);
            let vi = *weld.entry(weld_key(p)).or_insert_with(|| mesh.add_vert(p));
            cur.push(vi);
            if cur.len() == 3 {
                if mesh.faces.len() >= MAX_IMPORT_FACES {
                    return Err(format!("STL exceeds max face budget ({MAX_IMPORT_FACES})"));
                }
                if cur[0] != cur[1] && cur[1] != cur[2] && cur[2] != cur[0] {
                    mesh.add_face(SmallVec::from_slice(&cur), 0, Some("imported"));
                }
                cur.clear();
            }
        }
    }
    if mesh.faces.is_empty() {
        return Err("STL contained no valid triangles".into());
    }
    ensure_outward_winding_if_closed(&mut mesh);
    Ok(mesh)
}

fn mat4_identity() -> [[f64; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_mul(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    out
}

fn mat4_transform_pt(m: &[[f64; 4]; 4], p: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
        m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
        m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
    )
}

fn mat4_det3(m: &[[f64; 4]; 4]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Inverse-transpose of upper-left 3x3 for accurate normal transformation under arbitrary scale/mirror.
fn mat4_normal_matrix(m: &[[f64; 4]; 4]) -> [[f64; 3]; 3] {
    let a = m[0][0]; let b = m[0][1]; let c = m[0][2];
    let d = m[1][0]; let e = m[1][1]; let f = m[1][2];
    let g = m[2][0]; let h = m[2][1]; let i = m[2][2];
    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;
    let det = a * c00 + b * c01 + c * c02;
    if det.abs() < 1e-18 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let inv = 1.0 / det;
    [
        [c00 * inv, c01 * inv, c02 * inv],
        [c10 * inv, c11 * inv, c12 * inv],
        [c20 * inv, c21 * inv, c22 * inv],
    ]
}

fn mat3_transform_vec(m: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

fn decode_base64_simple(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((s.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err("invalid base64 byte in glTF data URI".into()),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn decode_uri_path(uri: &str) -> String {
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn load_gltf_uri_bytes(uri: &str, base_dir: Option<&Path>) -> Result<Vec<u8>, String> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let Some((_meta, payload)) = rest.split_once(',') else {
            return Err("malformed glTF data URI".into());
        };
        return decode_base64_simple(payload);
    }
    let dir = base_dir.ok_or_else(|| format!("glTF references external URI '{uri}' without base directory"))?;
    let rel = decode_uri_path(uri);
    let full = dir.join(&rel);
    std::fs::read(&full).map_err(|e| format!("read glTF resource {}: {e}", full.display()))
}

fn node_local_matrix(node: &Value) -> [[f64; 4]; 4] {
    if let Some(arr) = node.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 16 {
            // glTF column-major matrix
            let mut m = mat4_identity();
            for c in 0..4 {
                for r in 0..4 {
                    m[r][c] = arr[c * 4 + r].as_f64().unwrap_or(if r == c { 1.0 } else { 0.0 });
                }
            }
            return m;
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0)])
        .unwrap_or([0.0, 0.0, 0.0]);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(1.0), a[1].as_f64().unwrap_or(1.0), a[2].as_f64().unwrap_or(1.0)])
        .unwrap_or([1.0, 1.0, 1.0]);
    let q = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0), a[3].as_f64().unwrap_or(1.0)])
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let qlen = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let (qx, qy, qz, qw) = if qlen > 1e-12 {
        (q[0] / qlen, q[1] / qlen, q[2] / qlen, q[3] / qlen)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    let r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
    let r01 = 2.0 * (qx * qy - qz * qw);
    let r02 = 2.0 * (qx * qz + qy * qw);
    let r10 = 2.0 * (qx * qy + qz * qw);
    let r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
    let r12 = 2.0 * (qy * qz - qx * qw);
    let r20 = 2.0 * (qx * qz - qy * qw);
    let r21 = 2.0 * (qy * qz + qx * qw);
    let r22 = 1.0 - 2.0 * (qx * qx + qy * qy);
    [
        [r00 * s[0], r01 * s[1], r02 * s[2], t[0]],
        [r10 * s[0], r11 * s[1], r12 * s[2], t[1]],
        [r20 * s[0], r21 * s[1], r22 * s[2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Import a glTF 2.0 binary `.glb` mesh from bytes (positions, triangle indices, node transforms, PBR materials).
/// By default (`yup_override = None`), converts glTF 2.0 Y-up coordinates into Forma's Z-up convention
/// `(x, y, z) -> (x, -z, y)`, while auto-detecting legacy `forma-core 0.2`/`0.4` Z-up exports.
pub fn read_glb_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    read_glb_bytes_with_opts(bytes, None)
}

/// Import a glTF 2.0 binary `.glb` mesh from bytes with an optional explicit `yup` axis override.
pub fn read_glb_bytes_with_opts(bytes: &[u8], yup_override: Option<bool>) -> Result<PolyMesh, String> {
    if bytes.len() < 20 {
        return Err("GLB too short".into());
    }
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("GLB exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != 0x4654_6C67 {
        return Err("GLB invalid magic header (expected 'glTF')".into());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(format!("unsupported GLB version {version} (expected 2)"));
    }
    let mut off = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: Option<&[u8]> = None;
    while bytes.len().saturating_sub(off) >= 8 {
        let clen = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
        let ctype = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        off += 8;
        let end = off.checked_add(clen).ok_or("GLB chunk length overflow")?;
        if end > bytes.len() {
            return Err("GLB chunk length out of bounds".into());
        }
        let chunk = &bytes[off..end];
        if ctype == 0x4E4F_534A {
            json_slice = Some(chunk);
        } else if ctype == 0x004E_4942 {
            bin_slice = Some(chunk);
        }
        off = end;
    }
    let json_bytes = json_slice.ok_or("GLB missing JSON chunk")?;
    let bin = bin_slice.ok_or("GLB missing BIN chunk")?;
    let gltf: Value = serde_json::from_slice(json_bytes).map_err(|e| format!("GLB JSON parse: {e}"))?;
    read_gltf_parsed(&gltf, Some(bin), None, yup_override)
}

/// Import a glTF 2.0 `.gltf` file from disk (resolving relative `.bin` buffers & PNG/JPEG PBR textures).
pub fn read_gltf_path_with_opts(path: &Path, yup_override: Option<bool>) -> Result<PolyMesh, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("glTF JSON exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let gltf: Value = serde_json::from_slice(&bytes).map_err(|e| format!("glTF JSON parse: {e}"))?;
    read_gltf_parsed(&gltf, None, path.parent(), yup_override)
}

fn read_gltf_parsed(
    gltf: &Value,
    glb_bin: Option<&[u8]>,
    base_dir: Option<&Path>,
    yup_override: Option<bool>,
) -> Result<PolyMesh, String> {
    // Load all referenced buffers (buffer 0 may come from GLB BIN chunk or external URI)
    let mut loaded_buffers: Vec<Vec<u8>> = Vec::new();
    if let Some(bufs) = gltf.get("buffers").and_then(|v| v.as_array()) {
        for (bi, bobj) in bufs.iter().enumerate() {
            if let Some(uri) = bobj.get("uri").and_then(|v| v.as_str()) {
                loaded_buffers.push(load_gltf_uri_bytes(uri, base_dir)?);
            } else if bi == 0 {
                loaded_buffers.push(Vec::new()); // served zero-copy from `glb_bin`
            } else {
                return Err(format!("glTF buffer {bi} missing uri"));
            }
        }
    }
    let get_buf_slice = |buf_idx: usize| -> Result<&[u8], String> {
        if buf_idx == 0 {
            if let Some(b) = glb_bin {
                if loaded_buffers.first().map_or(true, |v| v.is_empty()) {
                    return Ok(b);
                }
            }
        }
        loaded_buffers
            .get(buf_idx)
            .map(|v| v.as_slice())
            .ok_or_else(|| format!("glTF buffer index {buf_idx} out of bounds"))
    };

    // Determine whether to convert glTF Y-up -> Forma Z-up: (x, y, z) -> (x, -z, y).
    let convert_yup = if let Some(explicit) = yup_override {
        explicit
    } else if let Some(flag) = gltf
        .get("asset")
        .and_then(|a| a.get("extras"))
        .and_then(|e| e.get("forma_yup"))
        .and_then(|v| v.as_bool())
    {
        flag
    } else {
        let gen = gltf
            .get("asset")
            .and_then(|a| a.get("generator"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        !(gen.starts_with("forma-core 0.2") || gen.starts_with("forma-core 0.4"))
    };

    let accessors = gltf.get("accessors").and_then(|v| v.as_array()).ok_or("glTF missing accessors")?;
    let buffer_views = gltf.get("bufferViews").and_then(|v| v.as_array()).ok_or("glTF missing bufferViews")?;
    let meshes_arr = gltf.get("meshes").and_then(|v| v.as_array()).ok_or("glTF missing meshes")?;
    let mats_arr = gltf.get("materials").and_then(|v| v.as_array());
    let textures_arr = gltf.get("textures").and_then(|v| v.as_array());
    let images_arr = gltf.get("images").and_then(|v| v.as_array());

    // Build node world transforms -> (mesh_idx, world_matrix) starting from active scene roots
    let mut mesh_instances: Vec<(usize, [[f64; 4]; 4])> = Vec::new();
    if let Some(nodes) = gltf.get("nodes").and_then(|v| v.as_array()) {
        let mut stack: Vec<(usize, [[f64; 4]; 4], usize)> = Vec::new();
        let active_scene_idx = gltf.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        if let Some(root_nodes) = gltf
            .get("scenes")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.get(active_scene_idx).or_else(|| arr.first()))
            .and_then(|sc| sc.get("nodes"))
            .and_then(|v| v.as_array())
        {
            for rn in root_nodes.iter().rev() {
                if let Some(ri) = rn.as_u64().map(|x| x as usize) {
                    if ri < nodes.len() {
                        stack.push((ri, mat4_identity(), 0));
                    }
                }
            }
        }
        if stack.is_empty() {
            let mut has_parent = vec![false; nodes.len()];
            for n in nodes {
                if let Some(ch) = n.get("children").and_then(|v| v.as_array()) {
                    for c in ch {
                        if let Some(ci) = c.as_u64().map(|x| x as usize) {
                            if ci < has_parent.len() {
                                has_parent[ci] = true;
                            }
                        }
                    }
                }
            }
            for (i, &hp) in has_parent.iter().enumerate() {
                if !hp {
                    stack.push((i, mat4_identity(), 0));
                }
            }
        }
        const MAX_GLB_NODE_VISITS: usize = 32_768;
        const MAX_GLB_MESH_INSTANCES: usize = 8_192;
        let mut visits = 0usize;
        while let Some((ni, parent_m, depth)) = stack.pop() {
            if depth > 64 || ni >= nodes.len() {
                continue;
            }
            visits += 1;
            if visits > MAX_GLB_NODE_VISITS {
                return Err(format!(
                    "glTF node hierarchy exceeds max traversal budget ({MAX_GLB_NODE_VISITS}; possible cycle or DAG blowup)"
                ));
            }
            let local = node_local_matrix(&nodes[ni]);
            let world = mat4_mul(&parent_m, &local);
            if let Some(mi) = nodes[ni].get("mesh").and_then(|v| v.as_u64()) {
                if mesh_instances.len() >= MAX_GLB_MESH_INSTANCES {
                    return Err(format!(
                        "glTF exceeds max mesh instance budget ({MAX_GLB_MESH_INSTANCES})"
                    ));
                }
                mesh_instances.push((mi as usize, world));
            }
            if let Some(ch) = nodes[ni].get("children").and_then(|v| v.as_array()) {
                for c in ch {
                    if let Some(ci) = c.as_u64() {
                        if let Ok(ci_usize) = usize::try_from(ci) {
                            stack.push((ci_usize, world, depth + 1));
                        }
                    }
                }
            }
        }
    }
    if mesh_instances.is_empty() {
        for i in 0..meshes_arr.len() {
            mesh_instances.push((i, mat4_identity()));
        }
    }

    let mut out = PolyMesh::new();
    let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut mat_map: HashMap<usize, u16> = HashMap::new();
    let mut decoded_tex_cache: HashMap<(usize, bool), u32> = HashMap::new();

    // Helper: lazily decode a glTF texture index into `out.textures` (deduplicated by (image_idx, is_srgb))
    let mut resolve_tex = |tex_obj: Option<&Value>, is_srgb: bool, out_mesh: &mut PolyMesh| -> Option<u32> {
        let tex_i = tex_obj?.get("index")?.as_u64()? as usize;
        let tex_entry = textures_arr?.get(tex_i)?;
        let img_i = tex_entry.get("source")?.as_u64()? as usize;
        if let Some(&slot) = decoded_tex_cache.get(&(img_i, is_srgb)) {
            return Some(slot);
        }
        let img_obj = images_arr?.get(img_i)?;
        let raw_bytes: Vec<u8> = if let Some(bvi) = img_obj.get("bufferView").and_then(|v| v.as_u64()) {
            let bv = buffer_views.get(bvi as usize)?;
            let buf_idx = bv.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let buf = get_buf_slice(buf_idx).ok()?;
            let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let len = bv.get("byteLength").and_then(|v| v.as_u64())? as usize;
            if off.checked_add(len).map_or(true, |e| e > buf.len()) {
                return None;
            }
            buf[off..off + len].to_vec()
        } else if let Some(uri) = img_obj.get("uri").and_then(|v| v.as_str()) {
            load_gltf_uri_bytes(uri, base_dir).ok()?
        } else {
            return None;
        };
        let tex: Texture2D = decode_image_bytes(&raw_bytes, is_srgb, MAX_TEXTURE_DIM).ok()?;
        let slot = out_mesh.textures.len() as u32;
        out_mesh.textures.push(Arc::new(tex));
        decoded_tex_cache.insert((img_i, is_srgb), slot);
        Some(slot)
    };

    // Helper: read an accessor's buffer slice, count, offset, stride, componentType
    let accessor_info = |acc_i: usize, default_stride: usize| -> Result<(&[u8], usize, usize, usize, u64), String> {
        let acc = accessors.get(acc_i).ok_or("glTF accessor OOB")?;
        let bv_i = acc.get("bufferView").and_then(|v| v.as_u64()).ok_or("glTF accessor missing bufferView")? as usize;
        let bv = buffer_views.get(bv_i).ok_or("glTF bufferView OOB")?;
        let buf_idx = bv.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let buf = get_buf_slice(buf_idx)?;
        let count = usize::try_from(acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0))
            .map_err(|_| "glTF accessor count overflow")?;
        let bv_off = usize::try_from(bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
            .map_err(|_| "glTF bufferView offset overflow")?;
        let acc_off = usize::try_from(acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
            .map_err(|_| "glTF accessor offset overflow")?;
        let off = bv_off.checked_add(acc_off).ok_or("glTF accessor offset overflow")?;
        let stride = usize::try_from(bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(default_stride as u64))
            .map_err(|_| "glTF stride overflow")?;
        let ctype = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5126);
        Ok((buf, count, off, stride, ctype))
    };

    // Preserve UV & sculpted normal seams on textured/UV-mapped assets; weld untextured CAD solids watertight!
    let gltf_has_textures = mats_arr.map_or(false, |ms| {
        ms.iter().any(|m| {
            m.get("normalTexture").is_some()
                || m.get("emissiveTexture").is_some()
                || m.get("occlusionTexture").is_some()
                || m.get("pbrMetallicRoughness").map_or(false, |p| {
                    p.get("baseColorTexture").is_some() || p.get("metallicRoughnessTexture").is_some()
                })
        })
    });
    // Track whether every emitted vertex has a valid imported normal
    let mut all_have_normals = true;

    for (mesh_idx, world_m) in mesh_instances {
        let Some(mobj) = meshes_arr.get(mesh_idx) else { continue };
        let Some(prims) = mobj.get("primitives").and_then(|v| v.as_array()) else { continue };
        let flip_winding = mat4_det3(&world_m) < 0.0;
        let norm_m = mat4_normal_matrix(&world_m);

        for prim in prims {
            let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
            if mode != 4 {
                continue;
            }
            let Some(attrs) = prim.get("attributes") else { continue };
            let Some(pos_acc_i) = attrs.get("POSITION").and_then(|v| v.as_u64()) else {
                continue;
            };
            if prim
                .get("extensions")
                .and_then(|e| e.get("KHR_draco_mesh_compression"))
                .is_some()
            {
                return Err(
                    "GLB uses KHR_draco_mesh_compression (not supported by Forma's zero-dep pure-Rust loader); decompress first (e.g. `gltf-transform copy in.glb out.glb` or re-export without Draco)"
                        .into(),
                );
            }

            let (pos_buf, pos_count, pos_off, pos_stride, _) = accessor_info(pos_acc_i as usize, 12)?;
            let pos_end = pos_count
                .checked_sub(1)
                .and_then(|last| last.checked_mul(pos_stride))
                .and_then(|span| pos_off.checked_add(span))
                .and_then(|end| end.checked_add(12));
            if pos_stride < 12 || pos_count == 0 || pos_end.map_or(true, |end| end > pos_buf.len()) {
                return Err("glTF POSITION buffer slice out of bounds".into());
            }
            if pos_count > MAX_IMPORT_FACES * 3 {
                return Err(format!("glTF POSITION vertex count ({pos_count}) exceeds budget"));
            }

            // Optional NORMAL attribute
            let norm_data: Option<Vec<Vec3>> = if let Some(n_acc_i) = attrs.get("NORMAL").and_then(|v| v.as_u64()) {
                if let Ok((nbuf, ncnt, noff, nstride, 5126)) = accessor_info(n_acc_i as usize, 12) {
                    let nend = ncnt
                        .checked_sub(1)
                        .and_then(|l| l.checked_mul(nstride))
                        .and_then(|s| noff.checked_add(s))
                        .and_then(|e| e.checked_add(12));
                    if ncnt == pos_count && nstride >= 12 && nend.map_or(false, |e| e <= nbuf.len()) {
                        let mut vn = Vec::with_capacity(ncnt);
                        for i in 0..ncnt {
                            let o = noff + i * nstride;
                            let nx = f32::from_le_bytes([nbuf[o], nbuf[o + 1], nbuf[o + 2], nbuf[o + 3]]) as f64;
                            let ny = f32::from_le_bytes([nbuf[o + 4], nbuf[o + 5], nbuf[o + 6], nbuf[o + 7]]) as f64;
                            let nz = f32::from_le_bytes([nbuf[o + 8], nbuf[o + 9], nbuf[o + 10], nbuf[o + 11]]) as f64;
                            let wn_raw = mat3_transform_vec(&norm_m, Vec3::new(nx, ny, nz));
                            let wn = if convert_yup {
                                Vec3::new(wn_raw.x, -wn_raw.z, wn_raw.y)
                            } else {
                                wn_raw
                            };
                            vn.push(if wn.len_sq() > 1e-18 { wn.normalized() } else { Vec3::Z });
                        }
                        Some(vn)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            // Optional TEXCOORD_0 attribute (supports f32=5126, u16-norm=5123, u8-norm=5121)
            let uv_data: Option<Vec<[f32; 2]>> = if let Some(uv_acc_i) = attrs.get("TEXCOORD_0").and_then(|v| v.as_u64()) {
                let default_s = match accessors.get(uv_acc_i as usize).and_then(|a| a.get("componentType")).and_then(|v| v.as_u64()) {
                    Some(5123) => 4,
                    Some(5121) => 2,
                    _ => 8,
                };
                if let Ok((ubuf, ucnt, uoff, ustride, uctype)) = accessor_info(uv_acc_i as usize, default_s) {
                    let elem_b = match uctype {
                        5126 => 8usize,
                        5123 => 4usize,
                        5121 => 2usize,
                        _ => 0usize,
                    };
                    let uend = if elem_b > 0 {
                        ucnt.checked_sub(1)
                            .and_then(|l| l.checked_mul(ustride))
                            .and_then(|s| uoff.checked_add(s))
                            .and_then(|e| e.checked_add(elem_b))
                    } else {
                        None
                    };
                    if ucnt == pos_count && ustride >= elem_b && elem_b > 0 && uend.map_or(false, |e| e <= ubuf.len()) {
                        let mut uvs = Vec::with_capacity(ucnt);
                        for i in 0..ucnt {
                            let o = uoff + i * ustride;
                            let uv = match uctype {
                                5126 => [
                                    f32::from_le_bytes([ubuf[o], ubuf[o + 1], ubuf[o + 2], ubuf[o + 3]]),
                                    f32::from_le_bytes([ubuf[o + 4], ubuf[o + 5], ubuf[o + 6], ubuf[o + 7]]),
                                ],
                                5123 => [
                                    u16::from_le_bytes([ubuf[o], ubuf[o + 1]]) as f32 * (1.0 / 65535.0),
                                    u16::from_le_bytes([ubuf[o + 2], ubuf[o + 3]]) as f32 * (1.0 / 65535.0),
                                ],
                                5121 => [
                                    ubuf[o] as f32 * (1.0 / 255.0),
                                    ubuf[o + 1] as f32 * (1.0 / 255.0),
                                ],
                                _ => [0.0, 0.0],
                            };
                            uvs.push(uv);
                        }
                        Some(uvs)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            // Optional COLOR_0 attribute R-channel -> per-vertex wind sway weight `[0..1]`
            let color_wind: Option<Vec<f32>> = if let Some(c_acc_i) = attrs.get("COLOR_0").and_then(|v| v.as_u64()) {
                let acc = accessors.get(c_acc_i as usize);
                let ctype = acc.and_then(|a| a.get("componentType")).and_then(|v| v.as_u64()).unwrap_or(0);
                let ncomp: usize = match acc.and_then(|a| a.get("type")).and_then(|v| v.as_str()) {
                    Some("VEC3") => 3,
                    Some("VEC4") => 4,
                    _ => 0,
                };
                let comp_b: usize = match ctype {
                    5126 => 4,
                    5123 => 2,
                    5121 => 1,
                    _ => 0,
                };
                let elem_b = ncomp * comp_b;
                if elem_b > 0 {
                    if let Ok((cbuf, ccnt, coff, cstride, _)) = accessor_info(c_acc_i as usize, elem_b) {
                        let cend = ccnt
                            .checked_sub(1)
                            .and_then(|l| l.checked_mul(cstride))
                            .and_then(|s| coff.checked_add(s))
                            .and_then(|e| e.checked_add(elem_b));
                        if ccnt == pos_count && cstride >= elem_b && cend.map_or(false, |e| e <= cbuf.len()) {
                            let mut ws = Vec::with_capacity(ccnt);
                            for i in 0..ccnt {
                                let o = coff + i * cstride;
                                let r = match ctype {
                                    5126 => f32::from_le_bytes([cbuf[o], cbuf[o + 1], cbuf[o + 2], cbuf[o + 3]]),
                                    5123 => u16::from_le_bytes([cbuf[o], cbuf[o + 1]]) as f32 * (1.0 / 65535.0),
                                    5121 => cbuf[o] as f32 * (1.0 / 255.0),
                                    _ => 0.0,
                                };
                                ws.push(r.clamp(0.0, 1.0));
                            }
                            Some(ws)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            // Preserve UV & sculpted normal seams on textured assets; weld untextured CAD solids watertight
            // (per-corner face.uvs are still preserved even on welded solids!).
            let preserve_seams = gltf_has_textures || color_wind.is_some();
            if !preserve_seams || norm_data.is_none() {
                all_have_normals = false;
            }
            if color_wind.is_some() && out.wind_weights.len() < out.verts.len() {
                out.wind_weights.resize(out.verts.len(), 0.0);
            }

            let mut local_v: Vec<usize> = Vec::with_capacity(pos_count);
            for i in 0..pos_count {
                let p_off = pos_off + i * pos_stride;
                let x = f32::from_le_bytes([pos_buf[p_off], pos_buf[p_off + 1], pos_buf[p_off + 2], pos_buf[p_off + 3]]) as f64;
                let y = f32::from_le_bytes([pos_buf[p_off + 4], pos_buf[p_off + 5], pos_buf[p_off + 6], pos_buf[p_off + 7]]) as f64;
                let z = f32::from_le_bytes([pos_buf[p_off + 8], pos_buf[p_off + 9], pos_buf[p_off + 10], pos_buf[p_off + 11]]) as f64;
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return Err("glTF contains non-finite vertex".into());
                }
                let wp_raw = mat4_transform_pt(&world_m, Vec3::new(x, y, z));
                let wp = if convert_yup {
                    Vec3::new(wp_raw.x, -wp_raw.z, wp_raw.y)
                } else {
                    wp_raw
                };
                let vi = if preserve_seams {
                    let id = out.add_vert(wp);
                    if let Some(ref vn) = norm_data {
                        out.vert_normals.push(vn[i]);
                    }
                    if let Some(ref cw) = color_wind {
                        out.wind_weights.push(cw[i]);
                    } else if !out.wind_weights.is_empty() {
                        out.wind_weights.push(0.0);
                    }
                    id
                } else {
                    *weld.entry(weld_key(wp)).or_insert_with(|| out.add_vert(wp))
                };
                local_v.push(vi);
            }

            // Full glTF 2.0 PBR material + texture channels
            let mat_slot: Option<u16> = prim
                .get("material")
                .and_then(|v| v.as_u64())
                .map(|mi| mi as usize)
                .and_then(|mi| {
                    if let Some(&slot) = mat_map.get(&mi) {
                        return Some(slot);
                    }
                    let mval = mats_arr?.get(mi)?;
                    let pbr = mval.get("pbrMetallicRoughness");
                    let base_tex = resolve_tex(pbr.and_then(|p| p.get("baseColorTexture")), true, &mut out);
                    let norm_obj = mval.get("normalTexture");
                    let norm_tex = resolve_tex(norm_obj, false, &mut out);
                    let normal_scale = norm_obj
                        .and_then(|n| n.get("scale"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.0) as f32;
                    let mr_tex = resolve_tex(pbr.and_then(|p| p.get("metallicRoughnessTexture")), false, &mut out);
                    let occ_obj = mval.get("occlusionTexture");
                    let occ_tex = resolve_tex(occ_obj, false, &mut out);
                    let occ_strength = occ_obj
                        .and_then(|o| o.get("strength"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.0) as f32;
                    let em_tex = resolve_tex(mval.get("emissiveTexture"), true, &mut out);

                    let default_col = if base_tex.is_some() {
                        [1.0, 1.0, 1.0, 1.0]
                    } else {
                        [0.72, 0.75, 0.80, 1.0]
                    };
                    let col = pbr
                        .and_then(|p| p.get("baseColorFactor"))
                        .and_then(|v| v.as_array())
                        .filter(|a| a.len() >= 3)
                        .map(|a| [
                            a[0].as_f64().unwrap_or(1.0) as f32,
                            a[1].as_f64().unwrap_or(1.0) as f32,
                            a[2].as_f64().unwrap_or(1.0) as f32,
                            a.get(3).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                        ])
                        .unwrap_or(default_col);

                    let default_metallic = if mr_tex.is_some() { 1.0 } else { 0.08 };
                    let default_roughness = if mr_tex.is_some() { 1.0 } else { 0.55 };
                    let metallic = pbr
                        .and_then(|p| p.get("metallicFactor"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(default_metallic) as f32;
                    let roughness = pbr
                        .and_then(|p| p.get("roughnessFactor"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(default_roughness) as f32;
                    let name = mval.get("name").and_then(|v| v.as_str()).unwrap_or("imported_mat").to_string();
                    let name_low = name.to_lowercase();

                    let emissive = mval
                        .get("emissiveFactor")
                        .and_then(|v| v.as_array())
                        .filter(|a| a.len() >= 3)
                        .map(|a| [
                            a[0].as_f64().unwrap_or(0.0) as f32,
                            a[1].as_f64().unwrap_or(0.0) as f32,
                            a[2].as_f64().unwrap_or(0.0) as f32,
                        ])
                        .unwrap_or([0.0, 0.0, 0.0]);
                    let ext_em_str = mval
                        .get("extensions")
                        .and_then(|e| e.get("KHR_materials_emissive_strength"))
                        .and_then(|e| e.get("emissiveStrength"))
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32);
                    let mut em_str = ext_em_str.unwrap_or_else(|| {
                        if emissive[0] + emissive[1] + emissive[2] > 1e-4 || em_tex.is_some() {
                            1.0
                        } else {
                            0.0
                        }
                    });
                    let mut final_em = emissive;
                    let mut transmission = 0.0f32;
                    let mut final_rough = roughness;
                    let mut alpha_cutoff = 0.0f32;

                    let base_has_alpha = base_tex
                        .and_then(|tid| out.textures.get(tid as usize))
                        .is_some_and(|tex| tex.rgba.chunks_exact(4).any(|px| px[3] < 250));
                    let alpha_mode = mval.get("alphaMode").and_then(|v| v.as_str()).unwrap_or("OPAQUE");
                    if alpha_mode == "MASK" && base_has_alpha {
                        alpha_cutoff = mval.get("alphaCutoff").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
                    } else if alpha_mode == "BLEND" {
                        if name_low.contains("glass") {
                            transmission = 0.88;
                            final_rough = final_rough.min(0.08);
                        } else if name_low.contains("flame") {
                            final_em = [1.0, 0.52, 0.14];
                            em_str = 14.0;
                            if base_has_alpha {
                                alpha_cutoff = 0.25;
                            }
                        } else if base_has_alpha {
                            // Foliage cards with real PNG alpha cutout (skip opaque JPG 3D geometry for 4x BVH speed!)
                            alpha_cutoff = 0.35;
                        }
                    }

                    // Give foliage/fern/leaf/twig/grass/shrub cards rich natural backlit translucency!
                    let subsurface = if alpha_cutoff > 0.0
                        || name_low.contains("leaf")
                        || name_low.contains("leaves")
                        || name_low.contains("twig")
                        || name_low.contains("fern")
                        || name_low.contains("grass")
                        || name_low.contains("shrub")
                    {
                        0.58
                    } else {
                        0.0
                    };

                    let shader = if name_low.contains("alpine_world") || name_low.contains("imax_alpine") {
                        crate::mesh::SHADER_ALPINE
                    } else {
                        crate::mesh::SHADER_STANDARD
                    };

                    let slot = out.materials.len() as u16;
                    out.materials.push(Material {
                        name,
                        color: col,
                        metallic,
                        roughness: final_rough,
                        emission: final_em,
                        emission_strength: em_str,
                        transmission,
                        subsurface,
                        shader,
                        base_color_tex: base_tex,
                        normal_tex: norm_tex,
                        metallic_roughness_tex: mr_tex,
                        emissive_tex: em_tex,
                        occlusion_tex: occ_tex,
                        normal_scale,
                        alpha_cutoff,
                        occlusion_strength: occ_strength,
                        ..Default::default()
                    });
                    mat_map.insert(mi, slot);
                    Some(slot)
                });

            // Read triangle indices (stored as local vertex indices into `0..pos_count`)
            let local_indices: Vec<usize> = if let Some(idx_acc_i) = prim.get("indices").and_then(|v| v.as_u64()) {
                let idx_acc = accessors.get(idx_acc_i as usize).ok_or("glTF indices accessor OOB")?;
                let ctype = idx_acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5123);
                let elem_sz = match ctype {
                    5121 => 1usize,
                    5123 => 2usize,
                    5125 => 4usize,
                    other => return Err(format!("glTF unsupported index componentType {other}")),
                };
                let (ibuf, count, ioff, _, _) = accessor_info(idx_acc_i as usize, elem_sz)?;
                let iend = count.checked_mul(elem_sz).and_then(|n| ioff.checked_add(n));
                if iend.map_or(true, |end| end > ibuf.len()) {
                    return Err("glTF indices buffer out of bounds".into());
                }
                if count > MAX_IMPORT_FACES * 3 + 3 {
                    return Err(format!("glTF exceeds max face budget ({MAX_IMPORT_FACES})"));
                }
                let mut v = Vec::with_capacity(count);
                for i in 0..count {
                    let o = ioff + i * elem_sz;
                    let ix = match ctype {
                        5121 => ibuf[o] as usize,
                        5123 => u16::from_le_bytes([ibuf[o], ibuf[o + 1]]) as usize,
                        5125 => u32::from_le_bytes([ibuf[o], ibuf[o + 1], ibuf[o + 2], ibuf[o + 3]]) as usize,
                        _ => 0,
                    };
                    if ix >= pos_count {
                        return Err("glTF index exceeds POSITION count".into());
                    }
                    v.push(ix);
                }
                v
            } else {
                (0..pos_count).collect()
            };

            for tri in local_indices.chunks_exact(3) {
                if out.faces.len() >= MAX_IMPORT_FACES {
                    return Err(format!("glTF exceeds max face budget ({MAX_IMPORT_FACES})"));
                }
                let (i0, i1, i2) = if flip_winding {
                    (tri[0], tri[2], tri[1])
                } else {
                    (tri[0], tri[1], tri[2])
                };
                let v0 = local_v[i0];
                let v1 = local_v[i1];
                let v2 = local_v[i2];
                if v0 != v1 && v1 != v2 && v2 != v0 {
                    let fi = out.add_face(SmallVec::from_slice(&[v0, v1, v2]), 0, Some("imported"));
                    if let Some(slot) = mat_slot {
                        out.faces[fi].mat_id = slot;
                    }
                    if let Some(ref uvs) = uv_data {
                        out.faces[fi].uvs = vec![uvs[i0], uvs[i1], uvs[i2]];
                    }
                }
            }
        }
    }

    if !all_have_normals || out.vert_normals.len() != out.verts.len() {
        out.vert_normals.clear();
    }
    if out.faces.is_empty() {
        return Err("glTF contained no triangle meshes".into());
    }
    if out.faces.len() <= 20_000 && out.textures.is_empty() && out.vert_normals.is_empty() {
        ensure_outward_winding_if_closed(&mut out);
    }
    Ok(out)
}

/// Import mesh bytes by format extension (`glb`, `obj`, `stl`, `step`, `stp`) with optional `yup` override for `.glb`.
pub fn import_mesh_bytes_with_opts(bytes: &[u8], ext: &str, yup: Option<bool>) -> Result<PolyMesh, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => read_glb_bytes_with_opts(bytes, yup),
        "obj" => read_obj_bytes(bytes),
        "stl" => read_stl_bytes(bytes),
        "step" | "stp" => crate::step_import::read_step_bytes(bytes),
        other => Err(format!(
            "unsupported import extension '.{other}' (supported: .glb, .gltf, .obj, .stl, .step, .stp)"
        )),
    }
}

/// Import mesh bytes by format extension (`glb`, `obj`, `stl`, `step`, `stp`).
pub fn import_mesh_bytes(bytes: &[u8], ext: &str) -> Result<PolyMesh, String> {
    import_mesh_bytes_with_opts(bytes, ext, None)
}

type AssetCacheKey = (PathBuf, Option<SystemTime>, u64, Option<bool>);

/// Import mesh file from disk by extension (`.glb`, `.gltf`, `.obj`, `.stl`, `.step`, `.stp`) with automatic
/// mtime-validated in-memory caching (makes multi-frame animation & instancing near-instant!).
pub fn import_mesh_with_opts(path: &Path, yup: Option<bool>) -> Result<PolyMesh, String> {
    static CACHE: OnceLock<Mutex<HashMap<AssetCacheKey, Arc<PolyMesh>>>> = OnceLock::new();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();

    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let cache_key = std::fs::metadata(&canon)
        .ok()
        .map(|m| (canon.clone(), m.modified().ok(), m.len(), yup));

    if let Some(ref key) = cache_key {
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some(hit) = guard.get(key) {
                return Ok((**hit).clone());
            }
        }
    }

    let mesh = if ext == "gltf" {
        read_gltf_path_with_opts(path, yup)?
    } else {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        import_mesh_bytes_with_opts(&bytes, &ext, yup)?
    };

    if let Some(key) = cache_key {
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(mut guard) = cache.lock() {
            if guard.len() >= 32 {
                guard.clear();
            }
            guard.insert(key, Arc::new(mesh.clone()));
        }
    }
    Ok(mesh)
}

/// Import mesh file from disk by extension (`.glb`, `.gltf`, `.obj`, `.stl`).
pub fn import_mesh(path: &Path) -> Result<PolyMesh, String> {
    import_mesh_with_opts(path, None)
}
