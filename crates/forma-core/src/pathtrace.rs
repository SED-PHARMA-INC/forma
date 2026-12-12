//! Pure-Rust, zero-dependency, multi-threaded physically-based GGX path tracer ("Tiny Cycles").
//!
//! Features:
//! - SAH-binned flat BVH with iterative traversal (handles 100k+ CAD triangles smoothly)
//! - Smooth interpolated per-corner normals + polygon-boundary edge mask for clean CAD wireframes
//! - Heitz (2018) GGX VNDF microfacet BRDF with Metallic, Clearcoat, IOR, Transmission, Emission & 3D micro-roughness
//! - Physical feathered gradient Area Softboxes (invisible to primary rays, reflected in chrome!), Spot & Point lights
//! - Perspective thin-lens camera with 9-blade polygonal bokeh Depth of Field
//! - Multi-pass output: `Pbr`, `Clay` (raytraced hemisphere AO), and `Wireframe` (reflective obsidian + luminous CAD edges)
//! - Full G-buffer (albedo, normal, linear depth) passed to `postfx` (A-Trous denoiser, AgX, 4-pt starlight streaks, bloom)

use crate::import::import_mesh;
use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use crate::postfx::{draw_title_overlay, postprocess_frame};
use crate::studio::{ComputeDevice, PostConfig, RenderMode, StudioCamera, StudioConfig, StudioLight};
use crate::texture::{load_hdr_cached, HdrEnvMap, Texture2D};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
#[cfg(target_os = "macos")]
use std::time::Instant;

const NO_INST: u32 = u32::MAX;

/// Self-calibrating CPU share in permille [30..550] for single-frame heterogeneous GPU+CPU rendering.
/// Automatically adapts from frame timings so ALL CPU cores and ALL Metal GPUs finish simultaneously!
#[cfg(target_os = "macos")]
static HYBRID_CPU_PERMIL: AtomicU32 = AtomicU32::new(75);

#[derive(Clone, Copy)]
struct F3(f32, f32, f32);

impl F3 {
    const ZERO: Self = Self(0.0, 0.0, 0.0);
    #[inline]
    fn from_vec3(v: Vec3) -> Self {
        Self(v.x as f32, v.y as f32, v.z as f32)
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1, self.2 + o.2)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1, self.2 - o.2)
    }
    #[inline]
    fn mul(self, s: f32) -> Self {
        Self(self.0 * s, self.1 * s, self.2 * s)
    }
    #[inline]
    fn mul3(self, o: Self) -> Self {
        Self(self.0 * o.0, self.1 * o.1, self.2 * o.2)
    }
    #[inline]
    fn dot(self, o: Self) -> f32 {
        self.0 * o.0 + self.1 * o.1 + self.2 * o.2
    }
    #[inline]
    fn cross(self, o: Self) -> Self {
        Self(
            self.1 * o.2 - self.2 * o.1,
            self.2 * o.0 - self.0 * o.2,
            self.0 * o.1 - self.1 * o.0,
        )
    }
    #[inline]
    fn len_sq(self) -> f32 {
        self.dot(self)
    }
    #[inline]
    fn len(self) -> f32 {
        self.len_sq().sqrt()
    }
    #[inline]
    fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-12 {
            self.mul(1.0 / l)
        } else {
            Self(0.0, 0.0, 1.0)
        }
    }
    #[inline]
    fn min(self, o: Self) -> Self {
        Self(self.0.min(o.0), self.1.min(o.1), self.2.min(o.2))
    }
    #[inline]
    fn max(self, o: Self) -> Self {
        Self(self.0.max(o.0), self.1.max(o.1), self.2.max(o.2))
    }
    #[inline]
    fn get(self, ax: usize) -> f32 {
        match ax {
            0 => self.0,
            1 => self.1,
            _ => self.2,
        }
    }
    #[inline]
    fn to_arr(self) -> [f32; 3] {
        [self.0, self.1, self.2]
    }
    #[inline]
    fn max_comp(self) -> f32 {
        self.0.max(self.1).max(self.2)
    }
}

#[derive(Clone, Copy)]
struct Tri {
    p0: F3,
    e1: F3,
    e2: F3,
    n0: F3,
    n1: F3,
    n2: F3,
    gn: F3,
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    mat_idx: u16,
    /// Bitmask of real polygon edges (bit0: v0-v1, bit1: v1-v2, bit2: v2-v0) for crisp wireframe!
    edge_mask: u8,
    /// True if triangle belongs to a stage/plinth surface (kept reflective in Wireframe mode).
    is_stage: bool,
    has_uv: bool,
}

impl Tri {
    #[inline]
    fn bounds(&self) -> (F3, F3) {
        let p1 = self.p0.add(self.e1);
        let p2 = self.p0.add(self.e2);
        let bmin = self.p0.min(p1).min(p2);
        let bmax = self.p0.max(p1).max(p2);
        (bmin, bmax)
    }
    #[inline]
    fn centroid(&self) -> F3 {
        let p1 = self.p0.add(self.e1);
        let p2 = self.p0.add(self.e2);
        self.p0.add(p1).add(p2).mul(1.0 / 3.0)
    }
}

#[derive(Clone, Copy)]
struct BvhNode {
    bmin: F3,
    bmax: F3,
    left_or_first: u32,
    count: u32, // 0 => internal node (left = left_or_first, right = left_or_first + 1)
}

#[derive(Clone, Copy)]
struct BvhInstance {
    inv_r0: [f32; 4],
    inv_r1: [f32; 4],
    inv_r2: [f32; 4],
    nrm_r0: [f32; 4],
    nrm_r1: [f32; 4],
    nrm_r2: [f32; 4],
    blas_node_base: u32,
    blas_tri_base: u32,
    blas_mat_base: u32,
    bmin: F3,
    bmax: F3,
}

impl BvhInstance {
    #[allow(clippy::too_many_arguments)]
    fn from_trs_wind(
        tx: f32,
        ty: f32,
        tz: f32,
        yaw: f32,
        sx: f32,
        sy: f32,
        sz: f32,
        shx: f32,
        shy: f32,
        local_min: F3,
        local_max: F3,
        blas_node_base: u32,
        blas_tri_base: u32,
        blas_mat_base: u32,
    ) -> Self {
        let sx = sx.max(1e-4);
        let sy = sy.max(1e-4);
        let sz = sz.max(1e-4);
        let (s, c) = yaw.sin_cos();
        let inv_sx = 1.0 / sx;
        let inv_sy = 1.0 / sy;
        let inv_sz = 1.0 / sz;

        // Forward 3x3 A:
        //   x_w = (c*sx)*x + (-s*sy)*y + (shx*sz)*z + tx
        //   y_w = (s*sx)*x + ( c*sy)*y + (shy*sz)*z + ty
        //   z_w =                        (    sz)*z + tz
        // Analytic inverse A^{-1}:
        let a00 = c * inv_sx;
        let a01 = s * inv_sx;
        let a02 = -(c * shx + s * shy) * inv_sx;
        let a10 = -s * inv_sy;
        let a11 = c * inv_sy;
        let a12 = (s * shx - c * shy) * inv_sy;
        let a22 = inv_sz;

        let inv_r0 = [a00, a01, a02, -(a00 * tx + a01 * ty + a02 * tz)];
        let inv_r1 = [a10, a11, a12, -(a10 * tx + a11 * ty + a12 * tz)];
        let inv_r2 = [0.0, 0.0, a22, -a22 * tz];

        // Normal matrix N = (A^{-1})^T (rows of N = columns of A^{-1})
        let nrm_r0 = [a00, a10, 0.0, 0.0];
        let nrm_r1 = [a01, a11, 0.0, 0.0];
        let nrm_r2 = [a02, a12, a22, 0.0];

        // Tight conservative world-space AABB by transforming all 8 local AABB corners
        let xs = [local_min.0, local_max.0];
        let ys = [local_min.1, local_max.1];
        let zs = [local_min.2, local_max.2];
        let mut bmin = F3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut bmax = F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &lx in &xs {
            for &ly in &ys {
                for &lz in &zs {
                    let x1 = c * (sx * lx) - s * (sy * ly);
                    let y1 = s * (sx * lx) + c * (sy * ly);
                    let z1 = sz * lz;
                    let wp = F3(x1 + shx * z1 + tx, y1 + shy * z1 + ty, z1 + tz);
                    bmin = bmin.min(wp);
                    bmax = bmax.max(wp);
                }
            }
        }

        Self {
            inv_r0,
            inv_r1,
            inv_r2,
            nrm_r0,
            nrm_r1,
            nrm_r2,
            blas_node_base,
            blas_tri_base,
            blas_mat_base,
            bmin,
            bmax,
        }
    }

    #[inline]
    fn centroid(&self) -> F3 {
        self.bmin.add(self.bmax).mul(0.5)
    }

    #[inline]
    fn transform_normal(&self, n_loc: F3) -> F3 {
        F3(
            self.nrm_r0[0] * n_loc.0 + self.nrm_r0[1] * n_loc.1 + self.nrm_r0[2] * n_loc.2,
            self.nrm_r1[0] * n_loc.0 + self.nrm_r1[1] * n_loc.1 + self.nrm_r1[2] * n_loc.2,
            self.nrm_r2[0] * n_loc.0 + self.nrm_r2[1] * n_loc.1 + self.nrm_r2[2] * n_loc.2,
        )
        .norm()
    }
}

struct CachedBlas {
    nodes: Vec<BvhNode>,
    tris: Vec<Tri>,
    mats: Vec<Material>,
    textures: Vec<Arc<Texture2D>>,
    local_min: F3,
    local_max: F3,
    #[cfg(target_os = "macos")]
    gpu_nodes: Vec<crate::gpu_metal::GpuBvhNode>,
    #[cfg(target_os = "macos")]
    gpu_tris: Vec<crate::gpu_metal::GpuTri>,
}

type FileCacheKey = (PathBuf, Option<SystemTime>, u64);

fn load_cached_blas(path: &Path) -> Result<Arc<CachedBlas>, String> {
    static BLAS_CACHE: OnceLock<Mutex<HashMap<FileCacheKey, Arc<CachedBlas>>>> = OnceLock::new();
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let key = std::fs::metadata(&canon)
        .ok()
        .map(|m| (canon.clone(), m.modified().ok(), m.len()));

    if let Some(ref k) = key {
        let cache = BLAS_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some(hit) = guard.get(k) {
                return Ok(Arc::clone(hit));
            }
        }
    }

    let mesh = import_mesh(path)?;
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("inst");
    let (mats, textures, local_tris, _pmin, _pmax) = build_part_tris(stem, &mesh)
        .ok_or_else(|| format!("instances: '{}' contains no valid geometry", path.display()))?;
    let blas_bvh = Bvh::build(local_tris);
    if blas_bvh.nodes.is_empty() {
        return Err(format!("instances: '{}' built empty BLAS", path.display()));
    }
    let local_min = blas_bvh.nodes[0].bmin;
    let local_max = blas_bvh.nodes[0].bmax;

    #[cfg(target_os = "macos")]
    let (gpu_nodes, gpu_tris) = {
        use crate::gpu_metal::{GpuBvhNode, GpuTri};
        let gn = blas_bvh
            .nodes
            .iter()
            .map(|n| GpuBvhNode {
                bmin: n.bmin.to_arr(),
                left_or_first: n.left_or_first,
                bmax: n.bmax.to_arr(),
                count: n.count,
            })
            .collect();
        let gt = blas_bvh
            .tris
            .iter()
            .map(|t| GpuTri {
                p0: t.p0.to_arr(),
                mat_idx: t.mat_idx as u32,
                e1: t.e1.to_arr(),
                edge_mask: t.edge_mask as u32,
                e2: t.e2.to_arr(),
                is_stage: if t.is_stage { 1 } else { 0 },
                n0: t.n0.to_arr(),
                uv0_x: t.uv0[0],
                n1: t.n1.to_arr(),
                uv0_y: t.uv0[1],
                n2: t.n2.to_arr(),
                uv1_x: t.uv1[0],
                gn: t.gn.to_arr(),
                uv1_y: t.uv1[1],
                uv2: t.uv2,
                has_uv: if t.has_uv { 1 } else { 0 },
                _pad: 0,
            })
            .collect();
        (gn, gt)
    };

    let cached = Arc::new(CachedBlas {
        nodes: blas_bvh.nodes,
        tris: blas_bvh.tris,
        mats,
        textures,
        local_min,
        local_max,
        #[cfg(target_os = "macos")]
        gpu_nodes,
        #[cfg(target_os = "macos")]
        gpu_tris,
    });

    if let Some(k) = key {
        let cache = BLAS_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(mut guard) = cache.lock() {
            if guard.len() >= 32 {
                guard.clear();
            }
            guard.insert(k, Arc::clone(&cached));
        }
    }
    Ok(cached)
}

fn load_cached_transforms(path: &Path) -> Result<Arc<Vec<[f32; 7]>>, String> {
    static XFORM_CACHE: OnceLock<Mutex<HashMap<FileCacheKey, Arc<Vec<[f32; 7]>>>>> = OnceLock::new();
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let key = std::fs::metadata(&canon)
        .ok()
        .map(|m| (canon.clone(), m.modified().ok(), m.len()));

    if let Some(ref k) = key {
        let cache = XFORM_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some(hit) = guard.get(k) {
                return Ok(Arc::clone(hit));
            }
        }
    }

    let bytes = std::fs::read(path).map_err(|e| format!("instances transforms read '{}': {e}", path.display()))?;
    if bytes.len() % 28 != 0 {
        return Err(format!(
            "instances transforms '{}': byte length {} is not a multiple of 28 (7 f32s per instance)",
            path.display(),
            bytes.len()
        ));
    }
    let count = bytes.len() / 28;
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(28) {
        let f = |i: usize| f32::from_le_bytes([chunk[i], chunk[i + 1], chunk[i + 2], chunk[i + 3]]);
        out.push([f(0), f(4), f(8), f(12), f(16), f(20), f(24)]);
    }
    let arc = Arc::new(out);
    if let Some(k) = key {
        let cache = XFORM_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(mut guard) = cache.lock() {
            if guard.len() >= 64 {
                guard.clear();
            }
            guard.insert(k, Arc::clone(&arc));
        }
    }
    Ok(arc)
}

struct Bvh {
    nodes: Vec<BvhNode>,
    tris: Vec<Tri>,
    has_static: bool,
    tlas_nodes: Vec<BvhNode>,
    tlas_insts: Vec<BvhInstance>,
}

impl Bvh {
    fn build(mut tris: Vec<Tri>) -> Self {
        let n = tris.len();
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                tris,
                has_static: false,
                tlas_nodes: Vec::new(),
                tlas_insts: Vec::new(),
            };
        }
        let mut centroids: Vec<F3> = tris.iter().map(|t| t.centroid()).collect();
        let mut tbounds: Vec<(F3, F3)> = tris.iter().map(|t| t.bounds()).collect();

        #[cfg(not(target_arch = "wasm32"))]
        if n >= 4096 {
            let n_threads = effective_cpu_threads(1);
            if n_threads >= 4 {
                return Self::build_parallel(tris, centroids, tbounds);
            }
        }

        let mut nodes = Vec::with_capacity(n * 2);
        nodes.push(BvhNode {
            bmin: F3::ZERO,
            bmax: F3::ZERO,
            left_or_first: 0,
            count: n as u32,
        });
        Self::subdivide(&mut nodes, &mut tris, &mut centroids, &mut tbounds, 0);
        Self {
            nodes,
            tris,
            has_static: true,
            tlas_nodes: Vec::new(),
            tlas_insts: Vec::new(),
        }
    }

    /// Partition one BVH node in-place using 8-bin SAH; returns `Some((left_idx, left_count))` if split.
    fn partition_node(
        nodes: &mut Vec<BvhNode>,
        tris: &mut [Tri],
        centroids: &mut [F3],
        tbounds: &mut [(F3, F3)],
        node_idx: usize,
    ) -> Option<(usize, usize)> {
        let first = nodes[node_idx].left_or_first as usize;
        let count = nodes[node_idx].count as usize;
        let mut bmin = F3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut bmax = F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut cmin = bmin;
        let mut cmax = bmax;
        for i in first..first + count {
            bmin = bmin.min(tbounds[i].0);
            bmax = bmax.max(tbounds[i].1);
            cmin = cmin.min(centroids[i]);
            cmax = cmax.max(centroids[i]);
        }
        nodes[node_idx].bmin = bmin;
        nodes[node_idx].bmax = bmax;
        if count <= 4 {
            return None;
        }

        let mut best_axis = 0usize;
        let mut best_pos = 0.0f32;
        let mut best_cost = f32::INFINITY;
        const BINS: usize = 8;

        for ax in 0..3 {
            let lo = cmin.get(ax);
            let hi = cmax.get(ax);
            let span = hi - lo;
            if span < 1e-7 {
                continue;
            }
            let scale = BINS as f32 / span;
            let mut b_min = [F3(f32::INFINITY, f32::INFINITY, f32::INFINITY); BINS];
            let mut b_max = [F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY); BINS];
            let mut b_cnt = [0usize; BINS];
            for i in first..first + count {
                let bi = (((centroids[i].get(ax) - lo) * scale) as usize).min(BINS - 1);
                b_cnt[bi] += 1;
                b_min[bi] = b_min[bi].min(tbounds[i].0);
                b_max[bi] = b_max[bi].max(tbounds[i].1);
            }

            let mut left_area = [0.0f32; BINS - 1];
            let mut left_cnt = [0usize; BINS - 1];
            let mut lmin = F3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
            let mut lmax = F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            let mut lsum = 0usize;
            for i in 0..BINS - 1 {
                lsum += b_cnt[i];
                lmin = lmin.min(b_min[i]);
                lmax = lmax.max(b_max[i]);
                left_cnt[i] = lsum;
                left_area[i] = if lsum > 0 { box_area(lmin, lmax) } else { 0.0 };
            }

            let mut rmin = F3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
            let mut rmax = F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            let mut rsum = 0usize;
            for i in (0..BINS - 1).rev() {
                rsum += b_cnt[i + 1];
                rmin = rmin.min(b_min[i + 1]);
                rmax = rmax.max(b_max[i + 1]);
                let ra = if rsum > 0 { box_area(rmin, rmax) } else { 0.0 };
                if left_cnt[i] > 0 && rsum > 0 {
                    let cost = left_cnt[i] as f32 * left_area[i] + rsum as f32 * ra;
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = ax;
                        best_pos = lo + (i + 1) as f32 * (span / BINS as f32);
                    }
                }
            }
        }

        let parent_cost = count as f32 * box_area(bmin, bmax);
        if best_cost >= parent_cost * 0.99 && count <= 12 {
            return None;
        }

        let mut i = first;
        let mut j = first + count;
        while i < j {
            if centroids[i].get(best_axis) < best_pos {
                i += 1;
            } else {
                j -= 1;
                tris.swap(i, j);
                centroids.swap(i, j);
                tbounds.swap(i, j);
            }
        }
        let mut left_count = i - first;
        if left_count == 0 || left_count == count {
            left_count = count / 2;
        }

        let left_idx = nodes.len();
        nodes.push(BvhNode {
            bmin: F3::ZERO,
            bmax: F3::ZERO,
            left_or_first: first as u32,
            count: left_count as u32,
        });
        nodes.push(BvhNode {
            bmin: F3::ZERO,
            bmax: F3::ZERO,
            left_or_first: (first + left_count) as u32,
            count: (count - left_count) as u32,
        });
        nodes[node_idx].left_or_first = left_idx as u32;
        nodes[node_idx].count = 0;
        Some((left_idx, left_count))
    }

    /// Multi-core parallel SAH-BVH builder: partitions top 3 levels into up to 8 disjoint subtrees
    /// and constructs all subtrees simultaneously across CPU threads!
    #[cfg(not(target_arch = "wasm32"))]
    fn build_parallel(mut tris: Vec<Tri>, mut centroids: Vec<F3>, mut tbounds: Vec<(F3, F3)>) -> Self {
        let n = tris.len();
        let mut top_nodes = Vec::with_capacity(32);
        top_nodes.push(BvhNode {
            bmin: F3::ZERO,
            bmax: F3::ZERO,
            left_or_first: 0,
            count: n as u32,
        });
        let mut frontier = vec![0usize];
        for _level in 0..3 {
            let mut next = Vec::with_capacity(frontier.len() * 2);
            for ni in frontier {
                if top_nodes[ni].count as usize > 128 {
                    if let Some((li, _)) = Self::partition_node(&mut top_nodes, &mut tris, &mut centroids, &mut tbounds, ni) {
                        next.push(li);
                        next.push(li + 1);
                    }
                }
            }
            frontier = next;
            if frontier.is_empty() {
                break;
            }
        }

        // Collect all remaining leaf slots in top_nodes sorted by starting triangle offset
        let mut leaves: Vec<(usize, usize, usize)> = top_nodes
            .iter()
            .enumerate()
            .filter(|(_, nd)| nd.count > 0)
            .map(|(ni, nd)| (ni, nd.left_or_first as usize, nd.count as usize))
            .collect();
        leaves.sort_by_key(|&(_, first, _)| first);

        // Build each disjoint subtree slice in parallel across CPU cores!
        let subtrees: Vec<(usize, usize, Vec<BvhNode>)> = std::thread::scope(|scope| {
            let mut t_rem = tris.as_mut_slice();
            let mut c_rem = centroids.as_mut_slice();
            let mut b_rem = tbounds.as_mut_slice();
            let mut cursor = 0usize;
            let mut handles = Vec::with_capacity(leaves.len());
            for &(slot_idx, first, count) in &leaves {
                let skip = first - cursor;
                let (_, tr_after) = t_rem.split_at_mut(skip);
                let (tr_sl, tr_rest) = tr_after.split_at_mut(count);
                t_rem = tr_rest;
                let (_, cn_after) = c_rem.split_at_mut(skip);
                let (cn_sl, cn_rest) = cn_after.split_at_mut(count);
                c_rem = cn_rest;
                let (_, tb_after) = b_rem.split_at_mut(skip);
                let (tb_sl, tb_rest) = tb_after.split_at_mut(count);
                b_rem = tb_rest;
                cursor = first + count;

                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(count * 2);
                    local.push(BvhNode {
                        bmin: F3::ZERO,
                        bmax: F3::ZERO,
                        left_or_first: 0,
                        count: count as u32,
                    });
                    Self::subdivide(&mut local, tr_sl, cn_sl, tb_sl, 0);
                    (slot_idx, first, local)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let total_nodes = top_nodes.len() + subtrees.iter().map(|(_, _, l)| l.len().saturating_sub(1)).sum::<usize>();
        let mut nodes = top_nodes;
        nodes.reserve(total_nodes.saturating_sub(nodes.len()));
        for (slot_idx, tri_off, local) in subtrees {
            let root = local[0];
            if root.count > 0 {
                nodes[slot_idx] = BvhNode {
                    bmin: root.bmin,
                    bmax: root.bmax,
                    left_or_first: root.left_or_first + tri_off as u32,
                    count: root.count,
                };
            } else {
                let base_off = nodes.len() as u32;
                let shift = base_off - 1;
                nodes[slot_idx] = BvhNode {
                    bmin: root.bmin,
                    bmax: root.bmax,
                    left_or_first: root.left_or_first + shift,
                    count: 0,
                };
                for mut nd in local.into_iter().skip(1) {
                    if nd.count > 0 {
                        nd.left_or_first += tri_off as u32;
                    } else {
                        nd.left_or_first += shift;
                    }
                    nodes.push(nd);
                }
            }
        }
        Self {
            nodes,
            tris,
            has_static: true,
            tlas_nodes: Vec::new(),
            tlas_insts: Vec::new(),
        }
    }

    fn subdivide(
        nodes: &mut Vec<BvhNode>,
        tris: &mut [Tri],
        centroids: &mut [F3],
        tbounds: &mut [(F3, F3)],
        node_idx: usize,
    ) {
        if let Some((left_idx, _)) = Self::partition_node(nodes, tris, centroids, tbounds, node_idx) {
            Self::subdivide(nodes, tris, centroids, tbounds, left_idx);
            Self::subdivide(nodes, tris, centroids, tbounds, left_idx + 1);
        }
    }

    /// Build a fast 8-bin SAH Top-Level Acceleration Structure (TLAS) over thousands of instanced BLAS objects!
    fn build_tlas(mut insts: Vec<BvhInstance>) -> (Vec<BvhNode>, Vec<BvhInstance>) {
        let n = insts.len();
        if n == 0 {
            return (Vec::new(), insts);
        }
        let mut centroids: Vec<F3> = insts.iter().map(|i| i.centroid()).collect();
        let mut nodes = Vec::with_capacity(n * 2);
        nodes.push(BvhNode {
            bmin: F3::ZERO,
            bmax: F3::ZERO,
            left_or_first: 0,
            count: n as u32,
        });
        Self::subdivide_tlas(&mut nodes, &mut insts, &mut centroids, 0);
        (nodes, insts)
    }

    fn subdivide_tlas(
        nodes: &mut Vec<BvhNode>,
        insts: &mut [BvhInstance],
        centroids: &mut [F3],
        node_idx: usize,
    ) {
        let first = nodes[node_idx].left_or_first as usize;
        let count = nodes[node_idx].count as usize;
        let mut bmin = F3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut bmax = F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut cmin = bmin;
        let mut cmax = bmax;
        for i in first..first + count {
            bmin = bmin.min(insts[i].bmin);
            bmax = bmax.max(insts[i].bmax);
            cmin = cmin.min(centroids[i]);
            cmax = cmax.max(centroids[i]);
        }
        nodes[node_idx].bmin = bmin;
        nodes[node_idx].bmax = bmax;
        if count <= 2 {
            return;
        }

        let mut best_axis = 0usize;
        let mut best_pos = 0.0f32;
        let mut best_cost = f32::INFINITY;
        const BINS: usize = 8;

        for ax in 0..3 {
            let lo = cmin.get(ax);
            let hi = cmax.get(ax);
            let span = hi - lo;
            if span < 1e-6 {
                continue;
            }
            let scale = BINS as f32 / span;
            let mut b_min = [F3(f32::INFINITY, f32::INFINITY, f32::INFINITY); BINS];
            let mut b_max = [F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY); BINS];
            let mut b_cnt = [0usize; BINS];
            for i in first..first + count {
                let bi = (((centroids[i].get(ax) - lo) * scale) as usize).min(BINS - 1);
                b_cnt[bi] += 1;
                b_min[bi] = b_min[bi].min(insts[i].bmin);
                b_max[bi] = b_max[bi].max(insts[i].bmax);
            }
            let mut left_area = [0.0f32; BINS - 1];
            let mut left_cnt = [0usize; BINS - 1];
            let mut lmin = F3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
            let mut lmax = F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            let mut lsum = 0usize;
            for i in 0..BINS - 1 {
                lsum += b_cnt[i];
                lmin = lmin.min(b_min[i]);
                lmax = lmax.max(b_max[i]);
                left_cnt[i] = lsum;
                left_area[i] = if lsum > 0 { box_area(lmin, lmax) } else { 0.0 };
            }
            let mut rmin = F3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
            let mut rmax = F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            let mut rsum = 0usize;
            for i in (0..BINS - 1).rev() {
                rsum += b_cnt[i + 1];
                rmin = rmin.min(b_min[i + 1]);
                rmax = rmax.max(b_max[i + 1]);
                let ra = if rsum > 0 { box_area(rmin, rmax) } else { 0.0 };
                if left_cnt[i] > 0 && rsum > 0 {
                    let cost = left_cnt[i] as f32 * left_area[i] + rsum as f32 * ra;
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = ax;
                        best_pos = lo + (i + 1) as f32 * (span / BINS as f32);
                    }
                }
            }
        }

        if !best_cost.is_finite() {
            return;
        }
        let mut i = first;
        let mut j = first + count;
        while i < j {
            if centroids[i].get(best_axis) < best_pos {
                i += 1;
            } else {
                j -= 1;
                insts.swap(i, j);
                centroids.swap(i, j);
            }
        }
        let mut left_count = i - first;
        if left_count == 0 || left_count == count {
            left_count = count / 2;
        }
        let left_idx = nodes.len();
        nodes.push(BvhNode {
            bmin: F3::ZERO,
            bmax: F3::ZERO,
            left_or_first: first as u32,
            count: left_count as u32,
        });
        nodes.push(BvhNode {
            bmin: F3::ZERO,
            bmax: F3::ZERO,
            left_or_first: (first + left_count) as u32,
            count: (count - left_count) as u32,
        });
        nodes[node_idx].left_or_first = left_idx as u32;
        nodes[node_idx].count = 0;
        Self::subdivide_tlas(nodes, insts, centroids, left_idx);
        Self::subdivide_tlas(nodes, insts, centroids, left_idx + 1);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn blas_intersect(
        &self,
        ro: F3,
        rd: F3,
        node_base: u32,
        tri_base: u32,
        mat_base: u32,
        inst_idx: u32,
        best_t: &mut f32,
        hit: &mut Option<Hit>,
        mats: &[Material],
        textures: &[Arc<Texture2D>],
    ) {
        let inv_d = F3(
            if rd.0.abs() > 1e-12 { 1.0 / rd.0 } else { 1e12 },
            if rd.1.abs() > 1e-12 { 1.0 / rd.1 } else { 1e12 },
            if rd.2.abs() > 1e-12 { 1.0 / rd.2 } else { 1e12 },
        );
        let root = &self.nodes[node_base as usize];
        if intersect_aabb(ro, inv_d, root.bmin, root.bmax, *best_t).is_none() {
            return;
        }
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        let mut cur = node_base;

        loop {
            let node = &self.nodes[cur as usize];
            if node.count > 0 {
                let start = (tri_base + node.left_or_first) as usize;
                let end = start + node.count as usize;
                for ti in start..end {
                    let tri = &self.tris[ti];
                    if let Some((t, u, v)) = intersect_tri(ro, rd, tri, *best_t) {
                        let m_idx = mat_base as usize + tri.mat_idx as usize;
                        let mat = &mats[m_idx];
                        if mat.alpha_cutoff > 1e-4 && tri.has_uv {
                            if let Some(tid) = mat.base_color_tex {
                                if let Some(tex) = textures.get(tid as usize) {
                                    let wb = 1.0 - u - v;
                                    let uv = [
                                        tri.uv0[0] * wb + tri.uv1[0] * u + tri.uv2[0] * v,
                                        tri.uv0[1] * wb + tri.uv1[1] * u + tri.uv2[1] * v,
                                    ];
                                    if tex.sample_alpha(uv) < mat.alpha_cutoff {
                                        continue;
                                    }
                                }
                            }
                        }
                        *best_t = t;
                        *hit = Some(Hit {
                            t,
                            u,
                            v,
                            tri_idx: ti,
                            mat_idx: m_idx,
                            inst_idx,
                        });
                    }
                }
                if sp == 0 {
                    break;
                }
                sp -= 1;
                cur = stack[sp];
            } else {
                let l = node_base + node.left_or_first;
                let r = l + 1;
                let tl = intersect_aabb(ro, inv_d, self.nodes[l as usize].bmin, self.nodes[l as usize].bmax, *best_t);
                let tr = intersect_aabb(ro, inv_d, self.nodes[r as usize].bmin, self.nodes[r as usize].bmax, *best_t);
                match (tl, tr) {
                    (Some(dl), Some(dr)) => {
                        if dl < dr {
                            if sp < 64 {
                                stack[sp] = r;
                                sp += 1;
                            }
                            cur = l;
                        } else {
                            if sp < 64 {
                                stack[sp] = l;
                                sp += 1;
                            }
                            cur = r;
                        }
                    }
                    (Some(_), None) => cur = l,
                    (None, Some(_)) => cur = r,
                    (None, None) => {
                        if sp == 0 {
                            break;
                        }
                        sp -= 1;
                        cur = stack[sp];
                    }
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn blas_occluded(
        &self,
        ro: F3,
        rd: F3,
        t_max: f32,
        node_base: u32,
        tri_base: u32,
        mat_base: u32,
        mats: &[Material],
        textures: &[Arc<Texture2D>],
    ) -> bool {
        let inv_d = F3(
            if rd.0.abs() > 1e-12 { 1.0 / rd.0 } else { 1e12 },
            if rd.1.abs() > 1e-12 { 1.0 / rd.1 } else { 1e12 },
            if rd.2.abs() > 1e-12 { 1.0 / rd.2 } else { 1e12 },
        );
        let root = &self.nodes[node_base as usize];
        if intersect_aabb(ro, inv_d, root.bmin, root.bmax, t_max).is_none() {
            return false;
        }
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        let mut cur = node_base;
        loop {
            let node = &self.nodes[cur as usize];
            if node.count > 0 {
                let start = (tri_base + node.left_or_first) as usize;
                let end = start + node.count as usize;
                for ti in start..end {
                    let tri = &self.tris[ti];
                    if let Some((_t, u, v)) = intersect_tri(ro, rd, tri, t_max) {
                        let m_idx = mat_base as usize + tri.mat_idx as usize;
                        let mat = &mats[m_idx];
                        if mat.alpha_cutoff > 1e-4 && tri.has_uv {
                            if let Some(tid) = mat.base_color_tex {
                                if let Some(tex) = textures.get(tid as usize) {
                                    let wb = 1.0 - u - v;
                                    let uv = [
                                        tri.uv0[0] * wb + tri.uv1[0] * u + tri.uv2[0] * v,
                                        tri.uv0[1] * wb + tri.uv1[1] * u + tri.uv2[1] * v,
                                    ];
                                    if tex.sample_alpha(uv) < mat.alpha_cutoff {
                                        continue;
                                    }
                                }
                            }
                        }
                        return true;
                    }
                }
                if sp == 0 {
                    break;
                }
                sp -= 1;
                cur = stack[sp];
            } else {
                let l = node_base + node.left_or_first;
                let r = l + 1;
                let hl = intersect_aabb(ro, inv_d, self.nodes[l as usize].bmin, self.nodes[l as usize].bmax, t_max).is_some();
                let hr = intersect_aabb(ro, inv_d, self.nodes[r as usize].bmin, self.nodes[r as usize].bmax, t_max).is_some();
                match (hl, hr) {
                    (true, true) => {
                        if sp < 64 {
                            stack[sp] = r;
                            sp += 1;
                        }
                        cur = l;
                    }
                    (true, false) => cur = l,
                    (false, true) => cur = r,
                    (false, false) => {
                        if sp == 0 {
                            break;
                        }
                        sp -= 1;
                        cur = stack[sp];
                    }
                }
            }
        }
        false
    }

    #[inline]
    fn intersect(&self, ro: F3, rd: F3, t_max: f32, mats: &[Material], textures: &[Arc<Texture2D>]) -> Option<Hit> {
        let mut best_t = t_max;
        let mut hit: Option<Hit> = None;

        if self.has_static {
            self.blas_intersect(ro, rd, 0, 0, 0, NO_INST, &mut best_t, &mut hit, mats, textures);
        }

        if !self.tlas_nodes.is_empty() {
            let inv_d = F3(
                if rd.0.abs() > 1e-12 { 1.0 / rd.0 } else { 1e12 },
                if rd.1.abs() > 1e-12 { 1.0 / rd.1 } else { 1e12 },
                if rd.2.abs() > 1e-12 { 1.0 / rd.2 } else { 1e12 },
            );
            if intersect_aabb(ro, inv_d, self.tlas_nodes[0].bmin, self.tlas_nodes[0].bmax, best_t).is_some() {
                let mut stack = [0u32; 48];
                let mut sp = 0usize;
                let mut cur = 0u32;
                loop {
                    let node = &self.tlas_nodes[cur as usize];
                    if node.count > 0 {
                        let start = node.left_or_first as usize;
                        let end = start + node.count as usize;
                        for ii in start..end {
                            let inst = &self.tlas_insts[ii];
                            let ro_l = F3(
                                inst.inv_r0[0] * ro.0 + inst.inv_r0[1] * ro.1 + inst.inv_r0[2] * ro.2 + inst.inv_r0[3],
                                inst.inv_r1[0] * ro.0 + inst.inv_r1[1] * ro.1 + inst.inv_r1[2] * ro.2 + inst.inv_r1[3],
                                inst.inv_r2[0] * ro.0 + inst.inv_r2[1] * ro.1 + inst.inv_r2[2] * ro.2 + inst.inv_r2[3],
                            );
                            let rd_l = F3(
                                inst.inv_r0[0] * rd.0 + inst.inv_r0[1] * rd.1 + inst.inv_r0[2] * rd.2,
                                inst.inv_r1[0] * rd.0 + inst.inv_r1[1] * rd.1 + inst.inv_r1[2] * rd.2,
                                inst.inv_r2[0] * rd.0 + inst.inv_r2[1] * rd.1 + inst.inv_r2[2] * rd.2,
                            );
                            self.blas_intersect(
                                ro_l,
                                rd_l,
                                inst.blas_node_base,
                                inst.blas_tri_base,
                                inst.blas_mat_base,
                                ii as u32,
                                &mut best_t,
                                &mut hit,
                                mats,
                                textures,
                            );
                        }
                        if sp == 0 {
                            break;
                        }
                        sp -= 1;
                        cur = stack[sp];
                    } else {
                        let l = node.left_or_first;
                        let r = l + 1;
                        let tl = intersect_aabb(ro, inv_d, self.tlas_nodes[l as usize].bmin, self.tlas_nodes[l as usize].bmax, best_t);
                        let tr = intersect_aabb(ro, inv_d, self.tlas_nodes[r as usize].bmin, self.tlas_nodes[r as usize].bmax, best_t);
                        match (tl, tr) {
                            (Some(dl), Some(dr)) => {
                                if dl < dr {
                                    if sp < 48 {
                                        stack[sp] = r;
                                        sp += 1;
                                    }
                                    cur = l;
                                } else {
                                    if sp < 48 {
                                        stack[sp] = l;
                                        sp += 1;
                                    }
                                    cur = r;
                                }
                            }
                            (Some(_), None) => cur = l,
                            (None, Some(_)) => cur = r,
                            (None, None) => {
                                if sp == 0 {
                                    break;
                                }
                                sp -= 1;
                                cur = stack[sp];
                            }
                        }
                    }
                }
            }
        }
        hit
    }

    #[inline]
    fn occluded(&self, ro: F3, rd: F3, t_max: f32, mats: &[Material], textures: &[Arc<Texture2D>]) -> bool {
        if self.has_static && self.blas_occluded(ro, rd, t_max, 0, 0, 0, mats, textures) {
            return true;
        }
        if !self.tlas_nodes.is_empty() {
            let inv_d = F3(
                if rd.0.abs() > 1e-12 { 1.0 / rd.0 } else { 1e12 },
                if rd.1.abs() > 1e-12 { 1.0 / rd.1 } else { 1e12 },
                if rd.2.abs() > 1e-12 { 1.0 / rd.2 } else { 1e12 },
            );
            if intersect_aabb(ro, inv_d, self.tlas_nodes[0].bmin, self.tlas_nodes[0].bmax, t_max).is_some() {
                let mut stack = [0u32; 48];
                let mut sp = 0usize;
                let mut cur = 0u32;
                loop {
                    let node = &self.tlas_nodes[cur as usize];
                    if node.count > 0 {
                        let start = node.left_or_first as usize;
                        let end = start + node.count as usize;
                        for ii in start..end {
                            let inst = &self.tlas_insts[ii];
                            let ro_l = F3(
                                inst.inv_r0[0] * ro.0 + inst.inv_r0[1] * ro.1 + inst.inv_r0[2] * ro.2 + inst.inv_r0[3],
                                inst.inv_r1[0] * ro.0 + inst.inv_r1[1] * ro.1 + inst.inv_r1[2] * ro.2 + inst.inv_r1[3],
                                inst.inv_r2[0] * ro.0 + inst.inv_r2[1] * ro.1 + inst.inv_r2[2] * ro.2 + inst.inv_r2[3],
                            );
                            let rd_l = F3(
                                inst.inv_r0[0] * rd.0 + inst.inv_r0[1] * rd.1 + inst.inv_r0[2] * rd.2,
                                inst.inv_r1[0] * rd.0 + inst.inv_r1[1] * rd.1 + inst.inv_r1[2] * rd.2,
                                inst.inv_r2[0] * rd.0 + inst.inv_r2[1] * rd.1 + inst.inv_r2[2] * rd.2,
                            );
                            if self.blas_occluded(
                                ro_l,
                                rd_l,
                                t_max,
                                inst.blas_node_base,
                                inst.blas_tri_base,
                                inst.blas_mat_base,
                                mats,
                                textures,
                            ) {
                                return true;
                            }
                        }
                        if sp == 0 {
                            break;
                        }
                        sp -= 1;
                        cur = stack[sp];
                    } else {
                        let l = node.left_or_first;
                        let r = l + 1;
                        let hl = intersect_aabb(ro, inv_d, self.tlas_nodes[l as usize].bmin, self.tlas_nodes[l as usize].bmax, t_max).is_some();
                        let hr = intersect_aabb(ro, inv_d, self.tlas_nodes[r as usize].bmin, self.tlas_nodes[r as usize].bmax, t_max).is_some();
                        match (hl, hr) {
                            (true, true) => {
                                if sp < 48 {
                                    stack[sp] = r;
                                    sp += 1;
                                }
                                cur = l;
                            }
                            (true, false) => cur = l,
                            (false, true) => cur = r,
                            (false, false) => {
                                if sp == 0 {
                                    break;
                                }
                                sp -= 1;
                                cur = stack[sp];
                            }
                        }
                    }
                }
            }
        }
        false
    }
}

#[inline]
fn box_area(bmin: F3, bmax: F3) -> f32 {
    let e = bmax.sub(bmin);
    (e.0 * e.1 + e.1 * e.2 + e.2 * e.0).max(0.0)
}

#[inline]
fn intersect_aabb(ro: F3, inv_d: F3, bmin: F3, bmax: F3, t_max: f32) -> Option<f32> {
    let tx0 = (bmin.0 - ro.0) * inv_d.0;
    let tx1 = (bmax.0 - ro.0) * inv_d.0;
    let ty0 = (bmin.1 - ro.1) * inv_d.1;
    let ty1 = (bmax.1 - ro.1) * inv_d.1;
    let tz0 = (bmin.2 - ro.2) * inv_d.2;
    let tz1 = (bmax.2 - ro.2) * inv_d.2;
    let tmin = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(1e-5);
    let tmax = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(t_max);
    if tmax >= tmin { Some(tmin) } else { None }
}

#[inline]
fn intersect_tri(ro: F3, rd: F3, tri: &Tri, t_max: f32) -> Option<(f32, f32, f32)> {
    let h = rd.cross(tri.e2);
    let a = tri.e1.dot(h);
    if a.abs() < 1e-10 {
        return None;
    }
    let f = 1.0 / a;
    let s = ro.sub(tri.p0);
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(tri.e1);
    let v = f * rd.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * tri.e2.dot(q);
    if t > 1e-4 && t < t_max {
        Some((t, u, v))
    } else {
        None
    }
}

struct Hit {
    t: f32,
    u: f32,
    v: f32,
    tri_idx: usize,
    mat_idx: usize,
    inst_idx: u32,
}

#[derive(Clone, Copy)]
struct AreaCard {
    pos: F3,
    right: F3,
    up: F3,
    normal: F3,
    half_w: f32,
    half_h: f32,
    area: f32,
    color: F3,
    strength: f32,
    gradient: bool,
    camera_visible: bool,
}

impl AreaCard {
    fn from_light(
        pos: Vec3,
        target: Vec3,
        width: f64,
        height: f64,
        color: [f32; 3],
        strength: f32,
        gradient: bool,
        camera_visible: bool,
    ) -> Self {
        let p = F3::from_vec3(pos);
        let t = F3::from_vec3(target);
        let normal = t.sub(p).norm();
        let ref_up = if normal.2.abs() < 0.96 {
            F3(0.0, 0.0, 1.0)
        } else {
            F3(0.0, 1.0, 0.0)
        };
        let right = normal.cross(ref_up).norm();
        let up = right.cross(normal).norm();
        let w = (width as f32).max(1e-4);
        let h = (height as f32).max(1e-4);
        Self {
            pos: p,
            right,
            up,
            normal,
            half_w: w * 0.5,
            half_h: h * 0.5,
            area: w * h,
            color: F3(color[0], color[1], color[2]),
            strength,
            gradient,
            camera_visible,
        }
    }

    #[inline]
    fn eval_emission(&self, lu: f32, lv: f32) -> F3 {
        let falloff = if self.gradient {
            // Smooth cubic EASE feathering across both U and V -> silky liquid-chrome reflections!
            let fu = (1.0 - lu.abs()).clamp(0.0, 1.0);
            let fv = (1.0 - lv.abs()).clamp(0.0, 1.0);
            let su = fu * fu * (3.0 - 2.0 * fu);
            let sv = fv * fv * (3.0 - 2.0 * fv);
            su * sv
        } else {
            1.0
        };
        self.color.mul(self.strength * falloff)
    }

    #[inline]
    fn intersect(&self, ro: F3, rd: F3, t_max: f32, is_primary: bool) -> Option<(f32, F3)> {
        if is_primary && !self.camera_visible {
            return None;
        }
        let denom = rd.dot(self.normal);
        // Emit from front side facing the scene (normal points toward target, so ray going toward light has rd.dot(normal) < 0)
        if denom >= -1e-6 {
            return None;
        }
        let t = self.pos.sub(ro).dot(self.normal) / denom;
        if t <= 1e-4 || t >= t_max {
            return None;
        }
        let hit_p = ro.add(rd.mul(t)).sub(self.pos);
        let lu = hit_p.dot(self.right) / self.half_w;
        let lv = hit_p.dot(self.up) / self.half_h;
        if lu.abs() <= 1.0 && lv.abs() <= 1.0 {
            Some((t, self.eval_emission(lu, lv)))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct SpotLight {
    pos: F3,
    dir: F3,
    color: F3,
    energy: f32,
    cos_outer: f32,
    cos_inner: f32,
    radius: f32,
}

#[derive(Clone, Copy)]
struct PointLight {
    pos: F3,
    color: F3,
    energy: f32,
    radius: f32,
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    #[inline]
    fn new(seed: u64) -> Self {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        s ^= s >> 30;
        s = s.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s ^= s >> 27;
        Self(s | 1)
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 32) as u32
    }
    #[inline]
    fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
}

#[inline]
fn build_onb(n: F3) -> (F3, F3) {
    let sign = if n.2 >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.2);
    let b = n.0 * n.1 * a;
    let t = F3(1.0 + sign * n.0 * n.0 * a, sign * b, -sign * n.0);
    let bt = F3(b, sign + n.1 * n.1 * a, -n.1);
    (t, bt)
}

#[inline]
fn hash3(ix: i32, iy: i32, iz: i32) -> f32 {
    let mut h = (ix.wrapping_mul(374_761_393))
        ^ (iy.wrapping_mul(668_265_263))
        ^ (iz.wrapping_mul(1_274_126_177));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) as u32 & 0xFFFF) as f32 * (1.0 / 65535.0)
}

/// Fast 3D procedural value noise [0..1] for micro-roughness (obsidian stone & hand-polished chrome).
fn value_noise_3d(p: F3) -> f32 {
    let ix = p.0.floor() as i32;
    let iy = p.1.floor() as i32;
    let iz = p.2.floor() as i32;
    let fx = p.0 - ix as f32;
    let fy = p.1 - iy as f32;
    let fz = p.2 - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let c000 = hash3(ix, iy, iz);
    let c100 = hash3(ix + 1, iy, iz);
    let c010 = hash3(ix, iy + 1, iz);
    let c110 = hash3(ix + 1, iy + 1, iz);
    let c001 = hash3(ix, iy, iz + 1);
    let c101 = hash3(ix + 1, iy, iz + 1);
    let c011 = hash3(ix, iy + 1, iz + 1);
    let c111 = hash3(ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}

/// Heitz (2018) GGX Visible Normal Distribution Function (VNDF) importance sampling in local tangent frame (+Z = normal).
#[inline]
fn sample_ggx_vndf(ve: F3, alpha: f32, u1: f32, u2: f32) -> F3 {
    let vh = F3(alpha * ve.0, alpha * ve.1, ve.2).norm();
    let lensq = vh.0 * vh.0 + vh.1 * vh.1;
    let t1 = if lensq > 1e-12 {
        F3(-vh.1, vh.0, 0.0).mul(1.0 / lensq.sqrt())
    } else {
        F3(1.0, 0.0, 0.0)
    };
    let t2 = vh.cross(t1);
    let r = u1.clamp(0.0, 0.999_999).sqrt();
    let phi = 2.0 * std::f32::consts::PI * u2;
    let px = r * phi.cos();
    let mut py = r * phi.sin();
    let s = 0.5 * (1.0 + vh.2);
    py = (1.0 - s) * (1.0 - px * px).max(0.0).sqrt() + s * py;
    let pz = (1.0 - px * px - py * py).max(0.0).sqrt();
    let nh = t1.mul(px).add(t2.mul(py)).add(vh.mul(pz));
    F3(alpha * nh.0, alpha * nh.1, nh.2.max(1e-5)).norm()
}

#[inline]
fn ggx_d(ndh: f32, alpha2: f32) -> f32 {
    let d = ndh * ndh * (alpha2 - 1.0) + 1.0;
    alpha2 / (std::f32::consts::PI * d * d + 1e-7)
}

#[inline]
fn smith_g1(ndv: f32, alpha2: f32) -> f32 {
    2.0 * ndv / (ndv + (alpha2 + (1.0 - alpha2) * ndv * ndv).max(1e-7).sqrt())
}

#[inline]
fn fresnel_schlick(f0: F3, cos_theta: f32) -> F3 {
    let m = (1.0 - cos_theta).clamp(0.0, 1.0);
    let m5 = m * m * m * m * m;
    F3(
        f0.0 + (1.0 - f0.0) * m5,
        f0.1 + (1.0 - f0.1) * m5,
        f0.2 + (1.0 - f0.2) * m5,
    )
}

#[inline]
fn sample_cosine_hemisphere(u1: f32, u2: f32) -> F3 {
    let r = u1.clamp(0.0, 1.0).sqrt();
    let phi = 2.0 * std::f32::consts::PI * u2;
    F3(r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt())
}

/// Evaluate combined GGX specular + Lambertian diffuse + Clearcoat BRDF for direct lighting NEE.
#[inline]
fn eval_brdf(n: F3, v: F3, l: F3, base: F3, metallic: f32, rough: f32, coat: f32, coat_rough: f32, ior: f32) -> F3 {
    let ndl = n.dot(l);
    let ndv = n.dot(v);
    if ndl <= 1e-5 || ndv <= 1e-5 {
        return F3::ZERO;
    }
    let h = v.add(l).norm();
    let ndh = n.dot(h).max(0.0);
    let vdh = v.dot(h).max(0.0);

    let r_diel = ((ior - 1.0) / (ior + 1.0)).powi(2).clamp(0.02, 0.2);
    let f0 = F3(
        r_diel * (1.0 - metallic) + base.0 * metallic,
        r_diel * (1.0 - metallic) + base.1 * metallic,
        r_diel * (1.0 - metallic) + base.2 * metallic,
    );
    let f = fresnel_schlick(f0, vdh);
    let alpha = (rough * rough).max(0.0025);
    let alpha2 = alpha * alpha;
    let d = ggx_d(ndh, alpha2);
    let g = smith_g1(ndv, alpha2) * smith_g1(ndl, alpha2);
    let spec = f.mul((d * g / (4.0 * ndv * ndl + 1e-6)).min(40.0));

    let kd = F3(1.0 - f.0, 1.0 - f.1, 1.0 - f.2).mul(1.0 - metallic);
    let diff = base.mul3(kd).mul(1.0 / std::f32::consts::PI);

    let mut total = diff.add(spec);
    if coat > 1e-3 {
        let ca = (coat_rough * coat_rough).max(0.0015);
        let ca2 = ca * ca;
        let cd = ggx_d(ndh, ca2);
        let cg = smith_g1(ndv, ca2) * smith_g1(ndl, ca2);
        let cf = 0.04 + 0.96 * (1.0 - vdh).clamp(0.0, 1.0).powi(5);
        let cspec = (cd * cg * cf * coat / (4.0 * ndv * ndl + 1e-6)).min(35.0);
        total = total.mul(1.0 - coat * cf).add(F3(cspec, cspec, cspec));
    }
    total
}

/// Sample polygonal bokeh disk (e.g., 9-blade luxury cinema lens aperture).
#[inline]
fn sample_bokeh_disk(blades: u32, u1: f32, u2: f32) -> (f32, f32) {
    let r = u1.sqrt();
    let theta = 2.0 * std::f32::consts::PI * u2;
    if blades >= 3 && blades <= 16 {
        let n = blades as f32;
        let sector = std::f32::consts::TAU / n;
        let local = (theta % sector) - sector * 0.5;
        let poly_r = (sector * 0.5).cos() / local.cos().max(0.1);
        let rr = r * poly_r;
        (rr * theta.cos(), rr * theta.sin())
    } else {
        (r * theta.cos(), r * theta.sin())
    }
}

struct PreparedScene {
    bvh: Bvh,
    static_node_count: usize,
    static_tri_count: usize,
    used_blases: Vec<Arc<CachedBlas>>,
    mats: Vec<Material>,
    textures: Vec<Arc<Texture2D>>,
    hdri: Option<Arc<HdrEnvMap>>,
    areas: Vec<AreaCard>,
    spots: Vec<SpotLight>,
    points: Vec<PointLight>,
    cam: StudioCamera,
    world_col: F3,
    world_str: f32,
    sky: crate::studio::SkyConfig,
    time_sec: f32,
}

fn build_part_tris(part_name: &str, mesh: &PolyMesh) -> Option<(Vec<Material>, Vec<Arc<Texture2D>>, Vec<Tri>, Vec3, Vec3)> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return None;
    }
    let lname = part_name.to_lowercase();
    let is_stage = mesh.textures.is_empty()
        && (lname.contains("plinth") || lname.contains("floor") || lname.contains("stage") || lname.contains("pedestal") || lname.contains("base"));

    let use_imported_vn = mesh.vert_normals.len() == mesh.verts.len();
    let mut smoothed_mesh;
    let m_ref = if !use_imported_vn && mesh.smooth_angle_deg.is_none() {
        smoothed_mesh = mesh.clone();
        smoothed_mesh.smooth_angle_deg = Some(32.0);
        smoothed_mesh.weighted_normals = true;
        &smoothed_mesh
    } else {
        mesh
    };

    let corner_n: Option<Vec<Vec<Vec3>>> = if use_imported_vn {
        None
    } else {
        Some(m_ref.compute_corner_normals())
    };
    let part_mats = if m_ref.materials.is_empty() {
        vec![Material::default()]
    } else {
        m_ref.materials.clone()
    };
    let max_mat = part_mats.len().saturating_sub(1);

    let mut p_min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut p_max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &v in &m_ref.verts {
        p_min = Vec3::new(p_min.x.min(v.x), p_min.y.min(v.y), p_min.z.min(v.z));
        p_max = Vec3::new(p_max.x.max(v.x), p_max.y.max(v.y), p_max.z.max(v.z));
    }

    let mut local_tris = Vec::with_capacity(m_ref.faces.len());
    for (fi, f) in m_ref.faces.iter().enumerate() {
        let k = f.verts.len();
        if k < 3 {
            continue;
        }
        let local_mat = (f.mat_id as usize).min(max_mat) as u16;
        let has_uv = f.uvs.len() == k;

        // Ultra-fast path for triangle faces (100% of scanned GLB/glTF photogrammetry meshes!)
        if k == 3 {
            let a = f.verts[0];
            let b = f.verts[1];
            let c = f.verts[2];
            let p0 = F3::from_vec3(m_ref.verts[a]);
            let p1 = F3::from_vec3(m_ref.verts[b]);
            let p2 = F3::from_vec3(m_ref.verts[c]);
            let e1 = p1.sub(p0);
            let e2 = p2.sub(p0);
            let cr = e1.cross(e2);
            if cr.len_sq() <= 1e-20 {
                continue;
            }
            let gn_f = cr.norm();
            let (n0, n1, n2) = if use_imported_vn {
                (
                    F3::from_vec3(m_ref.vert_normals[a]).norm(),
                    F3::from_vec3(m_ref.vert_normals[b]).norm(),
                    F3::from_vec3(m_ref.vert_normals[c]).norm(),
                )
            } else {
                let cns = &corner_n.as_ref().unwrap()[fi];
                (
                    F3::from_vec3(cns[0]).norm(),
                    F3::from_vec3(cns[1]).norm(),
                    F3::from_vec3(cns[2]).norm(),
                )
            };
            let (uv0, uv1, uv2) = if has_uv {
                (f.uvs[0], f.uvs[1], f.uvs[2])
            } else {
                ([0.0, 0.0], [0.0, 0.0], [0.0, 0.0])
            };
            local_tris.push(Tri {
                p0,
                e1,
                e2,
                n0,
                n1,
                n2,
                gn: gn_f,
                uv0,
                uv1,
                uv2,
                mat_idx: local_mat,
                edge_mask: 7,
                is_stage,
                has_uv,
            });
            continue;
        }

        let gn = m_ref.face_normal(fi);
        if gn.len_sq() <= 1e-18 {
            continue;
        }
        let find_corner = |vi: usize| -> usize { f.verts.iter().position(|&x| x == vi).unwrap_or(0) };
        let is_poly_edge = |ci_a: usize, ci_b: usize| -> bool { (ci_a + 1) % k == ci_b || (ci_b + 1) % k == ci_a };
        let gn_f = F3::from_vec3(gn);
        for [a, b, c] in m_ref.triangulate_face(fi) {
            let ca = find_corner(a);
            let cb = find_corner(b);
            let cc = find_corner(c);
            let p0 = F3::from_vec3(m_ref.verts[a]);
            let p1 = F3::from_vec3(m_ref.verts[b]);
            let p2 = F3::from_vec3(m_ref.verts[c]);
            let e1 = p1.sub(p0);
            let e2 = p2.sub(p0);
            if e1.cross(e2).len_sq() <= 1e-20 {
                continue;
            }
            let mut mask = 0u8;
            if is_poly_edge(ca, cb) { mask |= 1; }
            if is_poly_edge(cb, cc) { mask |= 2; }
            if is_poly_edge(cc, ca) { mask |= 4; }
            let (n0, n1, n2) = if use_imported_vn {
                (
                    F3::from_vec3(m_ref.vert_normals[a]).norm(),
                    F3::from_vec3(m_ref.vert_normals[b]).norm(),
                    F3::from_vec3(m_ref.vert_normals[c]).norm(),
                )
            } else {
                let cns = &corner_n.as_ref().unwrap()[fi];
                (
                    F3::from_vec3(cns[ca]).norm(),
                    F3::from_vec3(cns[cb]).norm(),
                    F3::from_vec3(cns[cc]).norm(),
                )
            };
            let (uv0, uv1, uv2) = if has_uv {
                (f.uvs[ca], f.uvs[cb], f.uvs[cc])
            } else {
                ([0.0, 0.0], [0.0, 0.0], [0.0, 0.0])
            };
            local_tris.push(Tri {
                p0,
                e1,
                e2,
                n0,
                n1,
                n2,
                gn: gn_f,
                uv0,
                uv1,
                uv2,
                mat_idx: local_mat,
                edge_mask: mask,
                is_stage,
                has_uv,
            });
        }
    }
    Some((part_mats, m_ref.textures.clone(), local_tris, p_min, p_max))
}

fn prepare_scene(parts: &[(&str, &PolyMesh)], studio: &StudioConfig) -> Result<PreparedScene, String> {
    let mut tris = Vec::new();
    let mut mats = Vec::new();
    let mut textures: Vec<Arc<Texture2D>> = Vec::new();
    let mut tex_ptr_map: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
    let mut g_min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut g_max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);

    type BuiltPart = Option<(Vec<Material>, Vec<Arc<Texture2D>>, Vec<Tri>, Vec3, Vec3)>;

    // Multi-core parallel triangulation & corner-normal computation across scene parts!
    let built_parts: Vec<BuiltPart> = {
        #[cfg(not(target_arch = "wasm32"))]
        if parts.len() >= 4 {
            let n_threads = effective_cpu_threads(4).min(parts.len());
            let chunk = parts.len().div_ceil(n_threads);
            let mut chunks_out: Vec<Vec<BuiltPart>> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for slice in parts.chunks(chunk) {
                    handles.push(scope.spawn(move || {
                        slice.iter().map(|&(name, mesh)| build_part_tris(name, mesh)).collect()
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            chunks_out.drain(..).flatten().collect()
        } else {
            parts.iter().map(|&(name, mesh)| build_part_tris(name, mesh)).collect()
        }
        #[cfg(target_arch = "wasm32")]
        {
            parts.iter().map(|&(name, mesh)| build_part_tris(name, mesh)).collect()
        }
    };

    for item in built_parts.into_iter().flatten() {
        let (mut part_mats, part_tex, mut local_tris, p_min, p_max) = item;
        // Deduplicate Arc<Texture2D> globally across scene instances so 20 trees share 1 GPU texture!
        let mut tex_remap: Vec<u32> = Vec::with_capacity(part_tex.len());
        for t in part_tex {
            let key = Arc::as_ptr(&t) as usize;
            let global_id = *tex_ptr_map.entry(key).or_insert_with(|| {
                let id = textures.len() as u32;
                textures.push(t);
                id
            });
            tex_remap.push(global_id);
        }
        let remap_opt = |slot: Option<u32>| -> Option<u32> {
            slot.and_then(|i| tex_remap.get(i as usize).copied())
        };
        for m in &mut part_mats {
            m.base_color_tex = remap_opt(m.base_color_tex);
            m.normal_tex = remap_opt(m.normal_tex);
            m.metallic_roughness_tex = remap_opt(m.metallic_roughness_tex);
            m.emissive_tex = remap_opt(m.emissive_tex);
            m.occlusion_tex = remap_opt(m.occlusion_tex);
        }

        let mat_base = mats.len() as u16;
        mats.extend(part_mats);
        g_min = Vec3::new(g_min.x.min(p_min.x), g_min.y.min(p_min.y), g_min.z.min(p_min.z));
        g_max = Vec3::new(g_max.x.max(p_max.x), g_max.y.max(p_max.y), g_max.z.max(p_max.z));
        for t in &mut local_tris {
            t.mat_idx += mat_base;
        }
        tris.extend(local_tris);
    }

    let mut bvh = Bvh::build(tris);
    let static_node_count = bvh.nodes.len();
    let static_tri_count = bvh.tris.len();
    let mut used_blases: Vec<Arc<CachedBlas>> = Vec::new();
    let mut blas_slot_map: HashMap<usize, (u32, u32, u32, F3, F3)> = HashMap::new();
    let mut all_insts: Vec<BvhInstance> = Vec::new();

    for grp in &studio.instances {
        let blas = load_cached_blas(Path::new(&grp.path))?;
        let blas_ptr = Arc::as_ptr(&blas) as usize;
        let (node_base, tri_base, mat_base, lmin, lmax) = match blas_slot_map.get(&blas_ptr).copied() {
            Some(slot) => slot,
            None => {
                let nb = bvh.nodes.len() as u32;
                let tb = bvh.tris.len() as u32;
                let mb = mats.len() as u32;

                // Deduplicate BLAS textures globally across scene + instances
                let mut tex_remap: Vec<u32> = Vec::with_capacity(blas.textures.len());
                for t in &blas.textures {
                    let key = Arc::as_ptr(t) as usize;
                    let global_id = *tex_ptr_map.entry(key).or_insert_with(|| {
                        let id = textures.len() as u32;
                        textures.push(Arc::clone(t));
                        id
                    });
                    tex_remap.push(global_id);
                }
                let remap_opt = |slot: Option<u32>| -> Option<u32> {
                    slot.and_then(|i| tex_remap.get(i as usize).copied())
                };
                for m_orig in &blas.mats {
                    let mut m = m_orig.clone();
                    m.base_color_tex = remap_opt(m.base_color_tex);
                    m.normal_tex = remap_opt(m.normal_tex);
                    m.metallic_roughness_tex = remap_opt(m.metallic_roughness_tex);
                    m.emissive_tex = remap_opt(m.emissive_tex);
                    m.occlusion_tex = remap_opt(m.occlusion_tex);
                    mats.push(m);
                }
                bvh.nodes.extend_from_slice(&blas.nodes);
                bvh.tris.extend_from_slice(&blas.tris);
                used_blases.push(Arc::clone(&blas));
                let slot = (nb, tb, mb, blas.local_min, blas.local_max);
                blas_slot_map.insert(blas_ptr, slot);
                slot
            }
        };

        let xforms = load_cached_transforms(Path::new(&grp.transforms_path))?;
        let dlen = (grp.wind_dir[0] * grp.wind_dir[0] + grp.wind_dir[1] * grp.wind_dir[1]).sqrt();
        let (dx, dy) = if dlen > 1e-5 {
            (grp.wind_dir[0] / dlen, grp.wind_dir[1] / dlen)
        } else {
            (0.88, 0.48)
        };
        let t_wind = if grp.time_sec != 0.0 { grp.time_sec } else { studio.time_sec };
        let w_str = grp.wind_strength;
        let w_spd = grp.wind_speed;
        let w_scl = grp.wind_scale;

        all_insts.reserve(xforms.len());
        for &[tx, ty, tz, yaw, sx, sy, sz] in xforms.iter() {
            let (shx, shy) = if w_str.abs() > 1e-5 {
                let proj = tx * dx + ty * dy;
                let cross_p = tx * (-dy) + ty * dx;
                let w1 = (proj * w_scl - t_wind * w_spd).sin();
                let w2 = 0.55 * (proj * w_scl * 2.13 + cross_p * w_scl * 1.37 - t_wind * w_spd * 1.71 + 1.4).sin();
                let w3 = 0.28 * (tx * 0.73 - ty * 0.91 + t_wind * w_spd * 2.65).cos();
                let gust = 0.35 + 0.65 * (0.5 + 0.5 * (w1 * 0.58 + w2 * 0.30 + w3 * 0.12));
                let lat = 0.22 * (cross_p * w_scl * 1.45 - t_wind * w_spd * 1.35 + tx * 0.21).sin();
                let amp = (w_str * gust).clamp(-0.62, 0.62);
                let lat_amp = (w_str * lat).clamp(-0.28, 0.28);
                (dx * amp - dy * lat_amp, dy * amp + dx * lat_amp)
            } else {
                (0.0, 0.0)
            };
            let inst = BvhInstance::from_trs_wind(
                tx, ty, tz, yaw, sx, sy, sz, shx, shy,
                lmin, lmax, node_base, tri_base, mat_base,
            );
            g_min = Vec3::new(
                g_min.x.min(inst.bmin.0 as f64),
                g_min.y.min(inst.bmin.1 as f64),
                g_min.z.min(inst.bmin.2 as f64),
            );
            g_max = Vec3::new(
                g_max.x.max(inst.bmax.0 as f64),
                g_max.y.max(inst.bmax.1 as f64),
                g_max.z.max(inst.bmax.2 as f64),
            );
            all_insts.push(inst);
        }
    }

    if !all_insts.is_empty() {
        let (t_nodes, t_insts) = Bvh::build_tlas(all_insts);
        bvh.tlas_nodes = t_nodes;
        bvh.tlas_insts = t_insts;
    }

    if !bvh.has_static && bvh.tlas_insts.is_empty() {
        return Err("cannot path-trace empty scene".into());
    }

    let center = (g_min + g_max) * 0.5;
    let span = (g_max - g_min).len().max(1e-3);

    // Camera (use explicit studio camera, or auto-frame a dramatic 3/4 luxury shot)
    let cam = studio.camera.clone().unwrap_or_else(|| StudioCamera {
        pos: center + Vec3::new(-span * 1.15, -span * 1.65, span * 0.58),
        target: center,
        up: Vec3::Z,
        lens_mm: 65.0,
        fstop: 5.6,
        focus_dist: None,
        blades: 9,
    });

    // Lights (use explicit lights, or auto-build a luxury 4-softbox studio rig scaled to scene!)
    let mut areas = Vec::new();
    let mut spots = Vec::new();
    let mut points = Vec::new();

    if studio.lights.is_empty() && !studio.sky.enabled {
        // Default Cartier/Jewelry Obsidian Studio Softbox Rig
        let s = span;
        areas.push(AreaCard::from_light(
            center + Vec3::new(-s * 0.5, -s * 0.5, s * 1.8),
            center,
            s * 2.4,
            s * 0.65,
            [0.96, 0.985, 1.0],
            14.0,
            true,
            false,
        ));
        areas.push(AreaCard::from_light(
            center + Vec3::new(-s * 1.8, -s * 1.5, s * 0.7),
            center,
            s * 1.9,
            s * 1.4,
            [0.94, 0.97, 1.0],
            6.5,
            true,
            false,
        ));
        areas.push(AreaCard::from_light(
            center + Vec3::new(s * 1.6, -s * 1.6, s * 0.6),
            center,
            s * 1.8,
            s * 1.2,
            [0.90, 0.94, 0.99],
            3.5,
            true,
            false,
        ));
        areas.push(AreaCard::from_light(
            center + Vec3::new(s * 1.4, s * 1.2, s * 1.1),
            center,
            s * 0.55,
            s * 2.0,
            [0.86, 0.94, 1.0],
            22.0,
            true,
            false,
        ));
        areas.push(AreaCard::from_light(
            center + Vec3::new(-s * 1.3, s * 1.3, s * 1.1),
            center,
            s * 0.55,
            s * 1.8,
            [0.93, 0.96, 1.0],
            16.0,
            true,
            false,
        ));
    } else {
        for l in &studio.lights {
            match *l {
                StudioLight::Area { pos, target, width, height, color, strength, gradient, camera_visible } => {
                    areas.push(AreaCard::from_light(pos, target, width, height, color, strength, gradient, camera_visible));
                }
                StudioLight::Spot { pos, target, color, energy, angle_deg, blend, radius } => {
                    let p = F3::from_vec3(pos);
                    let dir = F3::from_vec3(target).sub(p).norm();
                    let half_rad = (angle_deg.clamp(1.0, 175.0) * 0.5).to_radians() as f32;
                    let cos_outer = half_rad.cos();
                    let cos_inner = (half_rad * (1.0 - blend.clamp(0.0, 0.99) as f32)).cos();
                    spots.push(SpotLight {
                        pos: p,
                        dir,
                        color: F3(color[0], color[1], color[2]),
                        energy,
                        cos_outer,
                        cos_inner,
                        radius: radius as f32,
                    });
                }
                StudioLight::Point { pos, color, energy, radius } => {
                    points.push(PointLight {
                        pos: F3::from_vec3(pos),
                        color: F3(color[0], color[1], color[2]),
                        energy,
                        radius: radius as f32,
                    });
                }
            }
        }
    }

    let hdri = match studio.sky.hdri_path.as_deref() {
        Some(p) if !p.trim().is_empty() => Some(load_hdr_cached(Path::new(p))?),
        _ => None,
    };

    Ok(PreparedScene {
        bvh,
        static_node_count,
        static_tri_count,
        used_blases,
        mats,
        textures,
        hdri,
        areas,
        spots,
        points,
        cam,
        world_col: F3(studio.world_color[0], studio.world_color[1], studio.world_color[2]),
        world_str: studio.world_strength,
        sky: studio.sky.clone(),
        time_sec: studio.time_sec,
    })
}

#[inline]
fn smoothstep_f32(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-7)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn mix_f3(a: F3, b: F3, t: f32) -> F3 {
    a.mul(1.0 - t).add(b.mul(t))
}

fn fbm_3d_cpu(mut p: F3) -> f32 {
    let mut v = 0.0f32;
    let mut a = 0.5f32;
    for _ in 0..4 {
        v += a * value_noise_3d(p);
        p = F3(p.0 * 2.07 + 13.7, p.1 * 2.07 + 29.1, p.2 * 2.07 + 47.3);
        a *= 0.5;
    }
    v
}

fn fbm_2d_cpu(mut px: f32, mut py: f32) -> f32 {
    let mut v = 0.0f32;
    let mut a = 0.55f32;
    for _ in 0..4 {
        v += a * value_noise_3d(F3(px, py, 0.37));
        let nx = px * 1.65 - py * 1.25 + 7.1;
        let ny = px * 1.25 + py * 1.65 + 19.3;
        px = nx;
        py = ny;
        a *= 0.48;
    }
    v
}

/// 100% parity with `eval_sky_dome` in `pathtrace.metal` (gradient, Mie halo, backlit clouds, solar disc).
fn eval_cpu_sky(sc: &PreparedScene, rd: F3, include_disc: bool) -> F3 {
    if !sc.sky.enabled {
        return sc.world_col.mul(sc.world_str);
    }
    if let Some(ref hdri) = sc.hdri {
        let c = hdri.sample_dir(
            [rd.0, rd.1, rd.2],
            sc.sky.hdri_rot_deg.to_radians(),
            sc.sky.hdri_strength,
        );
        return F3(c[0], c[1], c[2]);
    }
    let sun_dir = F3::from_vec3(sc.sky.sun_dir).norm();
    let elev = rd.2.clamp(0.0, 1.0);
    let below = (-rd.2).clamp(0.0, 1.0);

    let h_t = (1.0 - elev).powf(2.6);
    let zen = F3(sc.sky.zenith[0], sc.sky.zenith[1], sc.sky.zenith[2]);
    let hor = F3(sc.sky.horizon[0], sc.sky.horizon[1], sc.sky.horizon[2]);
    let haze = F3(sc.sky.haze[0], sc.sky.haze[1], sc.sky.haze[2]);
    let sun_col = F3(sc.sky.sun_color[0], sc.sky.sun_color[1], sc.sky.sun_color[2]);
    let fog_col = F3(sc.sky.fog_color[0], sc.sky.fog_color[1], sc.sky.fog_color[2]);

    let mut sky = mix_f3(zen, hor, h_t);
    let band = (-(elev - 0.14).abs() * 9.5).exp();
    sky = sky.add(haze.mul(0.24 * band));

    if below > 1e-4 {
        sky = mix_f3(fog_col.mul(0.65), hor.mul(0.42), (-below * 5.0).exp());
    }

    let mu = rd.dot(sun_dir).max(0.0);
    let halo_wide = mu.powf(6.0);
    let halo_tight = mu.powf(64.0);
    let horiz_boost = 0.45 + 0.55 * (1.0 - elev).powf(1.6);
    sky = sky
        .add(haze.mul(halo_wide * 0.62 * horiz_boost))
        .add(sun_col.mul(halo_tight * 2.4));

    if sc.sky.clouds > 0.01 && rd.2 > 0.015 {
        let inv_d = 1.0 / (rd.2 + 0.13);
        let cpx = rd.0 * inv_d;
        let cpy = rd.1 * inv_d;
        let dx = sc.time_sec * 0.012;
        let dy = -sc.time_sec * 0.004;
        let c1 = fbm_2d_cpu(cpx * 0.42 + dx, cpy * 0.42 + dy);
        let c2 = fbm_2d_cpu(cpx * 1.15 - dx * 1.6 + 4.2, cpy * 1.15 - dy * 1.6 + 8.7);
        let mut cov = ((c1 * 0.72 + c2 * 0.28 - (0.64 - sc.sky.clouds * 0.34)) * 3.1).clamp(0.0, 1.0);
        let fade = smoothstep_f32(0.015, 0.18, rd.2) * (1.0 - 0.35 * smoothstep_f32(0.65, 0.98, rd.2));
        cov *= fade;
        let sun_rim = mu.powf(4.0) * 1.65 + mu.powf(22.0) * 3.2;
        let thin_edge = (1.0 - cov * 0.75).clamp(0.15, 1.0);
        let cloud_dark = mix_f3(zen.mul(0.85), fog_col.mul(0.75), h_t);
        let cloud_lit = haze.mul(0.75 + sun_rim * thin_edge).add(sun_col.mul(0.35 * mu.powf(10.0)));
        let lit_t = (0.28 + 0.55 * (1.0 - c2) + 0.45 * mu.powf(3.0)).clamp(0.0, 1.0);
        let cloud_col = mix_f3(cloud_dark, cloud_lit, lit_t);
        sky = mix_f3(sky, cloud_col, cov * 0.86);
    }

    if include_disc && sc.sky.sun_energy > 1e-4 {
        let cos_r = sc.sky.sun_radius_deg.clamp(0.1, 15.0).to_radians().cos();
        if mu > cos_r - 0.0018 {
            let disc = smoothstep_f32(cos_r - 0.0018, cos_r + 0.0004, mu);
            sky = sky.add(sun_col.mul(sc.sky.sun_energy * 2.8 * disc));
        }
    }
    sky
}

#[inline]
fn eval_hg_phase_cpu(cos_theta: f32, g: f32) -> f32 {
    let gc = g.clamp(-0.92, 0.92);
    let g2 = gc * gc;
    let d = (1.0 + g2 - 2.0 * gc * cos_theta).max(0.015);
    (1.0 - g2) / (12.566_371 * d * d.sqrt())
}

/// 100% parity with `integrate_primary_volume` in `pathtrace.metal` (16-step Cathedral Crepuscular God Rays!).
fn integrate_cpu_volume(sc: &PreparedScene, ro: F3, rd: F3, hit_t: f32, rng: &mut Rng) -> (f32, F3) {
    if !sc.sky.enabled || sc.sky.fog_density <= 1e-6 {
        return (1.0, F3::ZERO);
    }
    let vol_cap = (sc.sky.fog_height * 24.0).max(210.0).clamp(210.0, 2600.0);
    let max_t = hit_t.min(vol_cap);
    if max_t <= 0.25 {
        return (1.0, F3::ZERO);
    }
    let sun_dir = F3::from_vec3(sc.sky.sun_dir).norm();
    let sun_col = F3(sc.sky.sun_color[0], sc.sky.sun_color[1], sc.sky.sun_color[2]);
    let fog_col = F3(sc.sky.fog_color[0], sc.sky.fog_color[1], sc.sky.fog_color[2]);
    let mu = rd.dot(sun_dir);
    let phase = 0.06 + 0.94 * eval_hg_phase_cpu(mu, sc.sky.godray_g).min(11.5);
    let inv_h = 1.0 / sc.sky.fog_height.max(0.5);
    let mist_freq = (0.22 * inv_h).clamp(0.0025, 0.030);
    let drift = F3(sc.time_sec * 0.09, -sc.time_sec * 0.035, sc.time_sec * 0.015);

    let trace_rays = sc.sky.godrays > 1e-4 && sc.sky.sun_energy > 1e-4;
    let n_steps: usize = if trace_rays { 8 } else { 3 };
    let mut tr = 1.0f32;
    let mut rad = F3::ZERO;
    let mut t_prev = 0.25f32;
    for i in 0..n_steps {
        let u1 = (i + 1) as f32 / (n_steps as f32);
        let t_next = max_t * (0.14 * u1 + 0.86 * u1 * u1);
        let dt = (t_next - t_prev).max(1e-4);
        let tm = t_prev + (t_next - t_prev) * rng.f32();
        t_prev = t_next;

        let p = ro.add(rd.mul(tm));
        let h_rel = (p.2 - sc.sky.fog_base_z).max(0.0);
        let h_decay = (-h_rel * inv_h).exp();
        if h_decay < 0.025 {
            continue;
        }
        let mp = p.mul(mist_freq).add(drift);
        let mp2 = mp.mul(2.1).add(F3(5.7, 5.7, 5.7));
        let wisp = 0.62 + 0.68 * (0.65 * value_noise_3d(mp) + 0.35 * value_noise_3d(mp2));
        let sigma = sc.sky.fog_density * h_decay * wisp;
        if sigma < 1e-6 {
            continue;
        }

        let step_tr = (-sigma * dt).exp();
        let mut scatter = fog_col.mul(
            0.12 + 0.14 * (0.5 + 0.5 * rd.2).clamp(0.0, 1.0) + 0.16 * mu.max(0.0).powf(4.0),
        );
        if trace_rays && !sc.bvh.occluded(p, sun_dir, 1.0e6, &sc.mats, &sc.textures) {
            scatter = scatter.add(sun_col.mul(sc.sky.sun_energy * sc.sky.godrays * phase));
        }
        rad = rad.add(scatter.mul(tr * (1.0 - step_tr)));
        tr *= step_tr;
        if tr < 0.02 {
            break;
        }
    }
    (tr, rad)
}

/// 100% parity with `apply_procedural_shader` in `pathtrace.metal` (water, moss_rock, bark, foliage, waterfall, wood).
#[allow(clippy::too_many_arguments)]
fn apply_cpu_procedural_shader(
    shader_id: u32,
    scale: f32,
    hp: F3,
    hit_t: f32,
    time_sec: f32,
    fog_base_z: f32,
    n: &mut F3,
    base: &mut F3,
    rough: &mut f32,
    coat: &mut f32,
    extra_emit: &mut F3,
) {
    let sc = scale.max(0.02);
    match shader_id {
        1 => {
            let px = hp.0 * sc;
            let py = hp.1 * sc;
            let t = time_sec;
            let ph1 = (px * 0.86 + py * 0.51) * 1.15 + t * 1.45;
            let ph2 = (px * -0.64 + py * 0.77) * 2.05 - t * 1.95;
            let ph3 = (px * 0.35 + py * -0.94) * 4.10 + t * 2.75;
            let ph4 = (px * -0.91 + py * -0.41) * 7.60 - t * 3.30;
            let ph5 = (px * 0.18 + py * 0.98) * 12.4 + t * 4.10;
            let mut gx = ph1.cos() * 0.026 * 0.86
                + ph2.cos() * 0.020 * -0.64
                + ph3.cos() * 0.015 * 0.35
                + ph4.cos() * 0.010 * -0.91
                + ph5.cos() * 0.006 * 0.18;
            let mut gy = ph1.cos() * 0.026 * 0.51
                + ph2.cos() * 0.020 * 0.77
                + ph3.cos() * 0.015 * -0.94
                + ph4.cos() * 0.010 * -0.41
                + ph5.cos() * 0.006 * 0.98;
            let n0 = value_noise_3d(F3(px * 0.75 + t * 0.15, py * 0.75 - t * 0.09, t * 0.22));
            let nx = value_noise_3d(F3((px + 0.08) * 0.75 + t * 0.15, py * 0.75 - t * 0.09, t * 0.22));
            let ny = value_noise_3d(F3(px * 0.75 + t * 0.15, (py + 0.08) * 0.75 - t * 0.09, t * 0.22));
            gx += (nx - n0) * 0.38;
            gy += (ny - n0) * 0.38;
            let dist_atten = 1.0 / (1.0 + hit_t * 0.012);
            *n = n.add(F3(-gx * dist_atten, -gy * dist_atten, 0.0)).norm();
            *base = base.mul(0.85 + 0.35 * n0);
            *rough = (*rough * (0.85 + 0.35 * n0)).clamp(0.012, 0.12);
        }
        2 => {
            let p = hp.mul(0.28 * sc);
            let ps = F3(p.0, p.1, p.2 * 2.25);
            let f0 = fbm_3d_cpu(ps);
            let eps = 0.055;
            let fx = fbm_3d_cpu(F3(ps.0 + eps, ps.1, ps.2));
            let fy = fbm_3d_cpu(F3(ps.0, ps.1 + eps, ps.2));
            let fz = fbm_3d_cpu(F3(ps.0, ps.1, ps.2 + eps * 2.0));
            let grad = F3((fx - f0) / eps, (fy - f0) / eps, (fz - f0) / eps);
            let bump_atten = 1.0 / (1.0 + hit_t * 0.008);
            let tang_g = grad.sub(n.mul(grad.dot(*n)));
            *n = n.sub(tang_g.mul(0.34 * bump_atten)).norm();

            let detail = value_noise_3d(hp.mul(1.8 * sc));
            let strata = 0.74 + 0.42 * (hp.2 * 1.45 * sc + f0 * 6.5).sin() * 0.5 + 0.24 * (f0 - 0.5);
            let rock_col = base.mul((strata * (0.82 + 0.36 * detail)).clamp(0.42, 1.38));

            let slope = ((n.2 - 0.56) * 3.2).clamp(0.0, 1.0);
            let moss_patch = smoothstep_f32(0.36, 0.68, fbm_3d_cpu(hp.mul(0.19 * sc).add(F3(11.3, 3.7, 2.1))));
            let moss_w = slope
                * moss_patch
                * smoothstep_f32(fog_base_z + 0.08, fog_base_z + 1.4, hp.2)
                * (1.0 - smoothstep_f32(14.0, 34.0, hp.2));
            let mut moss_col = mix_f3(F3(0.065, 0.115, 0.042), F3(0.14, 0.17, 0.048), detail);
            let litter = smoothstep_f32(0.66, 0.80, value_noise_3d(hp.mul(1.15 * sc).add(F3(5.2, 17.4, 1.1))));
            let litter_col = mix_f3(F3(0.36, 0.075, 0.025), F3(0.55, 0.22, 0.035), detail);
            moss_col = mix_f3(moss_col, litter_col, litter * 0.58 * (1.0 - smoothstep_f32(4.0, 12.0, hp.2)));

            *base = mix_f3(rock_col, moss_col, moss_w * 0.82);

            let wet = 1.0 - smoothstep_f32(fog_base_z + 0.05, fog_base_z + 1.15, hp.2);
            *base = base.mul(1.0 - wet * 0.54);
            *rough = (*rough + (0.16 - *rough) * (wet * 0.85) + (detail - 0.5) * 0.14).clamp(0.12, 0.96);
            *coat = coat.max(wet * 0.55);
        }
        3 => {
            let p = F3(hp.0 * 5.2 * sc, hp.1 * 5.2 * sc, hp.2 * 1.15 * sc);
            let f0 = fbm_3d_cpu(p);
            let eps = 0.08;
            let fx = fbm_3d_cpu(F3(p.0 + eps, p.1, p.2));
            let fy = fbm_3d_cpu(F3(p.0, p.1 + eps, p.2));
            let fz = fbm_3d_cpu(F3(p.0, p.1, p.2 + eps));
            let grad = F3((fx - f0) / eps, (fy - f0) / eps, (fz - f0) / eps);
            let tang_g = grad.sub(n.mul(grad.dot(*n)));
            *n = n.sub(tang_g.mul(0.28 / (1.0 + hit_t * 0.025))).norm();
            let moss = smoothstep_f32(0.52, 0.82, n.2) * smoothstep_f32(0.45, 0.72, f0);
            *base = mix_f3(base.mul(0.62 + 0.72 * f0), F3(0.07, 0.11, 0.04), moss * 0.55);
            *rough = (*rough + (0.5 - f0) * 0.18).clamp(0.55, 0.96);
        }
        4 => {
            let v1 = value_noise_3d(hp.mul(0.85 * sc));
            let v2 = value_noise_3d(hp.mul(3.8 * sc).add(F3(9.1, 4.3, 2.7)));
            let deep_tint = base.mul3(F3(0.78, 0.58, 0.62));
            let gold_tint = base.mul3(F3(1.22, 1.48, 0.72));
            *base = mix_f3(deep_tint, gold_tint, (v1 * 0.75 + v2 * 0.25).clamp(0.0, 1.0));
            *rough = (*rough + (v2 - 0.5) * 0.14).clamp(0.28, 0.72);
        }
        5 => {
            let p = F3(hp.0 * 1.9 * sc, hp.1 * 1.9 * sc, (hp.2 * 0.52 + time_sec * 3.8) * sc);
            let streak1 = fbm_3d_cpu(p);
            let streak2 = fbm_3d_cpu(p.mul(2.4).add(F3(3.1, 7.2, time_sec * 2.4)));
            let foam = smoothstep_f32(0.32, 0.74, streak1 * 0.65 + streak2 * 0.35);
            *base = mix_f3(F3(0.32, 0.44, 0.48), F3(0.95, 0.93, 0.88), foam);
            *rough = 0.18 + (0.55 - 0.18) * foam;
            *extra_emit = F3(0.95, 0.82, 0.65).mul(foam * 0.55);
        }
        6 => {
            let p = F3(hp.0 * 6.5 * sc, hp.1 * 6.5 * sc, hp.2 * 1.4 * sc);
            let grain = value_noise_3d(p) * 0.65 + value_noise_3d(p.mul(3.0)) * 0.35;
            *base = base.mul(0.82 + 0.34 * grain);
            *rough = (*rough + (0.5 - grain) * 0.12).clamp(0.12, 0.88);
        }
        7 => {
            let macro_n = fbm_3d_cpu(hp.mul(0.012).add(F3(2.3, -1.7, 0.5)));
            let med_n = fbm_3d_cpu(hp.mul(0.048).add(F3(7.1, 4.2, 1.1)));
            let micro_n = fbm_3d_cpu(hp.mul(0.24));
            let turf_n = value_noise_3d(hp.mul(1.85));

            let lush_em = base.mul3(F3(0.88, 1.08, 0.64));
            let warm_gold = base.mul3(F3(1.42, 1.18, 0.52));
            let forest_moss = base.mul3(F3(0.42, 0.56, 0.34));
            let mut meadow = mix_f3(lush_em, warm_gold, smoothstep_f32(0.28, 0.72, macro_n * 0.68 + med_n * 0.32));
            meadow = mix_f3(meadow, forest_moss, smoothstep_f32(12.0, 34.0, hp.2) * 0.62);
            meadow = meadow.mul(0.76 + 0.44 * turf_n);

            let shore = 1.0 - smoothstep_f32(0.05, 1.35, hp.2 + (med_n - 0.5) * 0.55);
            let wet = 1.0 - smoothstep_f32(-0.2, 0.78, hp.2);
            let peb = fbm_3d_cpu(hp.mul(0.92));
            let cobble_col = mix_f3(F3(0.09, 0.085, 0.075), F3(0.23, 0.21, 0.18), peb).mul(1.0 - 0.50 * wet);
            let mut col = mix_f3(meadow, cobble_col, shore);
            let mut r_out = 0.90 + ((0.56 + (0.14 - 0.56) * wet) - 0.90) * shore;
            *coat = coat.max(wet * 0.65);

            let rp1 = F3(hp.0 * 0.026, hp.1 * 0.026, hp.2 * 0.068);
            let rp2 = F3(hp.0 * 0.095 + 4.1, hp.1 * 0.095 - 2.7, hp.2 * 0.22);
            let rf0 = 0.62 * fbm_3d_cpu(rp1) + 0.38 * fbm_3d_cpu(rp2);
            let eps = 0.065;
            let rfx = 0.62 * fbm_3d_cpu(F3(rp1.0 + eps, rp1.1, rp1.2))
                + 0.38 * fbm_3d_cpu(F3(rp2.0 + eps * 2.5, rp2.1, rp2.2));
            let rfy = 0.62 * fbm_3d_cpu(F3(rp1.0, rp1.1 + eps, rp1.2))
                + 0.38 * fbm_3d_cpu(F3(rp2.0, rp2.1 + eps * 2.5, rp2.2));
            let rfz = 0.62 * fbm_3d_cpu(F3(rp1.0, rp1.1, rp1.2 + eps * 2.2))
                + 0.38 * fbm_3d_cpu(F3(rp2.0, rp2.1, rp2.2 + eps * 5.0));
            let rgrad = F3((rfx - rf0) / eps, (rfy - rf0) / eps, (rfz - rf0) / eps);

            let slope_val = 1.0 - n.2.clamp(0.0, 1.0);
            let alt_rock = smoothstep_f32(22.0, 52.0, hp.2 + (macro_n - 0.5) * 18.0);
            let rock_m = (smoothstep_f32(0.18, 0.38, slope_val + (med_n - 0.5) * 0.09) * smoothstep_f32(8.0, 22.0, hp.2))
                .max(alt_rock * smoothstep_f32(0.07, 0.22, slope_val))
                .clamp(0.0, 1.0);
            let strata = smoothstep_f32(0.22, 0.78, rf0 * 0.65 + micro_n * 0.35);
            let crag_crack = smoothstep_f32(0.42, 0.54, (rf0 - 0.5).abs() * 2.0);
            let mut cliff_col = mix_f3(F3(0.032, 0.038, 0.048), F3(0.24, 0.22, 0.19), strata).mul(0.72 + 0.42 * crag_crack);
            let lichen = smoothstep_f32(0.44, 0.74, n.2)
                * (1.0 - smoothstep_f32(32.0, 68.0, hp.2))
                * smoothstep_f32(0.42, 0.72, med_n);
            cliff_col = mix_f3(cliff_col, F3(0.085, 0.135, 0.048), lichen * 0.62);
            col = mix_f3(col, cliff_col, rock_m);
            r_out = r_out + ((0.74 + (0.5 - micro_n) * 0.22).clamp(0.50, 0.96) - r_out) * rock_m;

            let snow_line = 58.0 + (macro_n - 0.5) * 32.0 + (med_n - 0.5) * 18.0;
            let snow_alt = smoothstep_f32(snow_line - 10.0, snow_line + 18.0, hp.2);
            let snow_cling = smoothstep_f32(0.46, 0.72, n.2 + (med_n - 0.45) * 0.34 - (rf0 - 0.5) * 0.28);
            let snow_m = (snow_alt * snow_cling).clamp(0.0, 1.0);
            let snow_col = mix_f3(F3(0.72, 0.81, 0.94), F3(0.96, 0.97, 0.99), 0.30 + 0.70 * micro_n);
            col = mix_f3(col, snow_col, snow_m);
            r_out = r_out + ((0.42 + 0.16 * (1.0 - micro_n)) - r_out) * snow_m;

            let bump_atten = 1.0 / (1.0 + hit_t * 0.0009);
            let bump_str = (0.68 * rock_m * (1.0 - 0.55 * snow_m) + 0.16 * snow_m + 0.08 * (1.0 - rock_m)) * bump_atten;
            let tang_g = rgrad.sub(n.mul(rgrad.dot(*n)));
            *n = n.sub(tang_g.mul(bump_str)).norm();
            *base = col;
            *rough = r_out.clamp(0.14, 0.96);
        }
        _ => {}
    }
}

fn trace_pbr(
    sc: &PreparedScene,
    mut ro: F3,
    mut rd: F3,
    rng: &mut Rng,
    max_bounces: usize,
) -> (F3, F3, F3, f32) {
    let mut radiance = F3::ZERO;
    let mut throughput = F3(1.0, 1.0, 1.0);
    let mut g_albedo = F3::ZERO;
    let mut g_normal = F3(0.0, 0.0, 1.0);
    let mut g_depth = f32::INFINITY;
    let mut last_was_specular = true;
    let mut primary_hit_t = f32::INFINITY;
    let pri_ro = ro;
    let pri_rd = rd;

    for bounce in 0..max_bounces {
        let is_primary = bounce == 0;
        let hit_opt = sc.bvh.intersect(ro, rd, f32::INFINITY, &sc.mats, &sc.textures);
        let t_geom = hit_opt.as_ref().map_or(f32::INFINITY, |h| h.t);

        // Check ray intersection against physical softbox area lights!
        let mut best_area_t = t_geom;
        let mut area_hit_em: Option<F3> = None;
        for ac in &sc.areas {
            if let Some((ta, em)) = ac.intersect(ro, rd, best_area_t, is_primary) {
                best_area_t = ta;
                area_hit_em = Some(em);
            }
        }
        if let Some(em) = area_hit_em {
            if is_primary {
                primary_hit_t = best_area_t;
            }
            // Only accumulate area light directly on specular/primary bounces to avoid double-counting NEE!
            if last_was_specular || is_primary {
                radiance = radiance.add(throughput.mul3(em));
            }
            break;
        }

        let Some(hit) = hit_opt else {
            let mut env = eval_cpu_sky(sc, rd, is_primary || last_was_specular);
            if !is_primary && !last_was_specular {
                let ep = env.max_comp();
                if ep > 4.0 {
                    env = env.mul(4.0 / ep);
                }
            }
            radiance = radiance.add(throughput.mul3(env));
            break;
        };

        if is_primary {
            primary_hit_t = hit.t;
        }

        // Fast aerial perspective mist on secondary reflections (matching pathtrace.metal!)
        if !is_primary && sc.sky.enabled && sc.sky.fog_density > 1e-6 {
            let d_sec = hit.t.min(180.0);
            let h_mid = (0.5 * (ro.2 + (ro.2 + rd.2 * d_sec)) - sc.sky.fog_base_z).max(0.0);
            let tr_sec = (-sc.sky.fog_density * d_sec * (-h_mid / sc.sky.fog_height.max(0.5)).exp()).exp();
            let fog_c = F3(sc.sky.fog_color[0], sc.sky.fog_color[1], sc.sky.fog_color[2]);
            radiance = radiance.add(throughput.mul3(fog_c).mul((1.0 - tr_sec) * 0.42));
            throughput = throughput.mul(tr_sec);
        }

        let tri = &sc.bvh.tris[hit.tri_idx];
        let mat = &sc.mats[hit.mat_idx];
        let w_bary = 1.0 - hit.u - hit.v;
        let mut n_loc = tri.n0.mul(w_bary).add(tri.n1.mul(hit.u)).add(tri.n2.mul(hit.v)).norm();
        let mut gn_loc = tri.gn;
        let mut gn = if hit.inst_idx != NO_INST {
            sc.bvh.tlas_insts[hit.inst_idx as usize].transform_normal(gn_loc)
        } else {
            gn_loc
        };
        let front_face = rd.dot(gn) < 0.0;
        if !front_face {
            gn = gn.mul(-1.0);
            gn_loc = gn_loc.mul(-1.0);
        }
        if n_loc.dot(gn_loc) < 0.0 {
            n_loc = n_loc.mul(-1.0);
        }
        let mut n = if hit.inst_idx != NO_INST {
            sc.bvh.tlas_insts[hit.inst_idx as usize].transform_normal(n_loc)
        } else {
            n_loc
        };
        let hit_p = ro.add(rd.mul(hit.t));
        let v = rd.mul(-1.0);

        let mut base = F3(mat.color[0], mat.color[1], mat.color[2]);
        let mut metallic = mat.metallic.clamp(0.0, 1.0);
        let mut rough = mat.roughness.clamp(0.012, 1.0);
        let mut coat = mat.coat.clamp(0.0, 1.0);
        let coat_rough = mat.coat_roughness.clamp(0.008, 1.0);
        let ior = mat.ior.clamp(1.01, 3.0);
        let mut proc_emit = F3::ZERO;

        // Full glTF 2.0 PBR Texture Sampling (100% parity with pathtrace.metal!)
        let mut uv = [0.0f32; 2];
        if tri.has_uv {
            uv = [
                tri.uv0[0] * w_bary + tri.uv1[0] * hit.u + tri.uv2[0] * hit.v,
                tri.uv0[1] * w_bary + tri.uv1[1] * hit.u + tri.uv2[1] * hit.v,
            ];
            if let Some(tid) = mat.base_color_tex {
                if let Some(tex) = sc.textures.get(tid as usize) {
                    let tc = tex.sample_bilinear(uv);
                    base = base.mul3(F3(tc[0], tc[1], tc[2]));
                }
            }
            if let Some(tid) = mat.metallic_roughness_tex {
                if let Some(tex) = sc.textures.get(tid as usize) {
                    let mr = tex.sample_bilinear(uv);
                    rough = (rough * mr[1]).clamp(0.012, 1.0);
                    metallic = (metallic * mr[2]).clamp(0.0, 1.0);
                }
            }
            if let Some(tid) = mat.occlusion_tex {
                if let Some(tex) = sc.textures.get(tid as usize) {
                    let ao = tex.sample_bilinear(uv)[0];
                    let w_ao = (mat.occlusion_strength * 0.72).clamp(0.0, 1.0);
                    base = base.mul(1.0 + (ao - 1.0) * w_ao);
                }
            }
            if let Some(tid) = mat.normal_tex {
                if let Some(tex) = sc.textures.get(tid as usize) {
                    let d1x = tri.uv1[0] - tri.uv0[0];
                    let d1y = tri.uv1[1] - tri.uv0[1];
                    let d2x = tri.uv2[0] - tri.uv0[0];
                    let d2y = tri.uv2[1] - tri.uv0[1];
                    let det = d1x * d2y - d1y * d2x;
                    if det.abs() > 1e-10 {
                        let inv_det = 1.0 / det;
                        let t_raw = tri.e1.mul(d2y).sub(tri.e2.mul(d1y)).mul(inv_det);
                        let b_raw = tri.e2.mul(d1x).sub(tri.e1.mul(d2x)).mul(inv_det);
                        let t_orth = t_raw.sub(n_loc.mul(n_loc.dot(t_raw)));
                        let t_len2 = t_orth.len_sq();
                        if t_len2 > 1e-10 {
                            let t_vec = t_orth.mul(1.0 / t_len2.sqrt());
                            let mut b_vec = n_loc.cross(t_vec);
                            if b_vec.dot(b_raw.mul(-1.0)) < 0.0 {
                                b_vec = b_vec.mul(-1.0);
                            }
                            let ns = tex.sample_bilinear(uv);
                            let nmx = (ns[0] * 2.0 - 1.0) * mat.normal_scale;
                            let nmy = (ns[1] * 2.0 - 1.0) * mat.normal_scale;
                            let nmz = (ns[2] * 2.0 - 1.0).max(0.05);
                            let pert_loc = t_vec.mul(nmx).add(b_vec.mul(nmy)).add(n_loc.mul(nmz)).norm();
                            let mut perturbed = if hit.inst_idx != NO_INST {
                                sc.bvh.tlas_insts[hit.inst_idx as usize].transform_normal(pert_loc)
                            } else {
                                pert_loc
                            };
                            let ndg = perturbed.dot(gn);
                            if ndg < 0.02 {
                                perturbed = perturbed.add(gn.mul(0.04 - ndg)).norm();
                            }
                            n = perturbed;
                        }
                    }
                }
            }
        }

        if mat.shader != 0 {
            apply_cpu_procedural_shader(
                mat.shader,
                mat.shader_scale,
                hit_p,
                hit.t,
                sc.time_sec,
                sc.sky.fog_base_z,
                &mut n,
                &mut base,
                &mut rough,
                &mut coat,
                &mut proc_emit,
            );
        } else if mat.micro_roughness > 1e-4 {
            let nval = value_noise_3d(hit_p.mul(18.0));
            rough = (rough + (nval - 0.5) * mat.micro_roughness).clamp(0.01, 0.98);
        }

        if is_primary {
            g_albedo = base;
            g_normal = n;
            g_depth = hit.t;
        }

        // Emissive mesh (with indirect-bounce firefly clamping matching pathtrace.metal!)
        if mat.emission_strength > 1e-4 {
            let mut em = F3(mat.emission[0], mat.emission[1], mat.emission[2]).mul(mat.emission_strength);
            if tri.has_uv {
                if let Some(tid) = mat.emissive_tex {
                    if let Some(tex) = sc.textures.get(tid as usize) {
                        let ec = tex.sample_bilinear(uv);
                        em = em.mul3(F3(ec[0], ec[1], ec[2]));
                    }
                }
            }
            if !is_primary {
                let em_peak = em.max_comp();
                if em_peak > 3.2 {
                    em = em.mul(3.2 / em_peak);
                }
            }
            radiance = radiance.add(throughput.mul3(em));
            break;
        }
        if proc_emit.0 + proc_emit.1 + proc_emit.2 > 1e-4 {
            radiance = radiance.add(throughput.mul3(proc_emit));
        }

        let shadow_ro = hit_p.add(gn.mul(2.5e-4));

        // Direct Directional Sun NEE with Soft Angular Penumbra + Contre-Jour Backlit Leaf Translucency (100% GPU parity!)
        if sc.sky.enabled && bounce < 2 && sc.sky.sun_energy > 1e-4 && mat.transmission < 0.5 {
            let sun_dir = F3::from_vec3(sc.sky.sun_dir).norm();
            let (st1, st2) = build_onb(sun_dir);
            let cos_r = sc.sky.sun_radius_deg.clamp(0.1, 15.0).to_radians().cos();
            let sin_r = (1.0 - cos_r * cos_r).max(0.0).sqrt();
            let (sdx, sdy) = sample_bokeh_disk(0, rng.f32(), rng.f32());
            let ldir = sun_dir.add(st1.mul(sdx * sin_r).add(st2.mul(sdy * sin_r))).norm();
            let sun_li = F3(sc.sky.sun_color[0], sc.sky.sun_color[1], sc.sky.sun_color[2]).mul(sc.sky.sun_energy);
            let ndl = n.dot(ldir);
            let back_view = v.mul(-1.0).dot(ldir).max(0.0).powi(3);
            if ndl > 1e-4 {
                if !sc.bvh.occluded(shadow_ro, ldir, 1.0e6, &sc.mats, &sc.textures) {
                    let brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                    radiance = radiance.add(throughput.mul3(brdf.mul3(sun_li).mul(ndl)));
                    if mat.subsurface > 1e-4 && back_view > 0.05 {
                        let sss_tint = base.mul3(F3(1.38, 1.42, 0.42));
                        radiance = radiance.add(
                            throughput.mul3(sss_tint.mul3(sun_li).mul(mat.subsurface * 0.48 * back_view * (1.0 - ndl * 0.6))),
                        );
                    }
                }
            } else if mat.subsurface > 1e-4 {
                let back_ndl = (-ndl).max(0.0);
                if back_ndl > 1e-4 && !sc.bvh.occluded(hit_p.add(ldir.mul(2.5e-3)), ldir, 1.0e6, &sc.mats, &sc.textures) {
                    let sss_tint = base.mul3(F3(1.38, 1.42, 0.42));
                    let sss_gain = mat.subsurface * (0.48 * back_ndl + 1.25 * back_view * (0.35 + 0.65 * back_ndl));
                    radiance = radiance.add(throughput.mul3(sss_tint.mul3(sun_li).mul(sss_gain)));
                }
            }
        }

        // Direct light Next-Event Estimation (NEE) for diffuse & glossy-rough surfaces
        let use_nee_areas = rough >= 0.08 && mat.transmission < 0.5;
        if use_nee_areas {
            for ac in &sc.areas {
                let su = rng.f32() * 2.0 - 1.0;
                let sv = rng.f32() * 2.0 - 1.0;
                let lp = ac.pos.add(ac.right.mul(su * ac.half_w)).add(ac.up.mul(sv * ac.half_h));
                let to_l = lp.sub(shadow_ro);
                let dist2 = to_l.len_sq();
                let dist = dist2.sqrt();
                let ldir = to_l.mul(1.0 / dist.max(1e-6));
                let cos_l = (-ldir.dot(ac.normal)).max(0.0);
                let ndl = n.dot(ldir);
                if ndl > 1e-4 && cos_l > 1e-4 && !sc.bvh.occluded(shadow_ro, ldir, dist - 3e-4, &sc.mats, &sc.textures) {
                    let le = ac.eval_emission(su, sv);
                    let brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                    let geom = (ndl * cos_l * ac.area / dist2.max(1e-4)).min(12.0);
                    radiance = radiance.add(throughput.mul3(brdf.mul3(le).mul(geom)));
                }
            }
        }

        // Spot lights NEE
        for sp in &sc.spots {
            let jitter = if sp.radius > 1e-4 {
                let (t1, t2) = build_onb(sp.dir);
                let (dx, dy) = sample_bokeh_disk(0, rng.f32(), rng.f32());
                t1.mul(dx * sp.radius).add(t2.mul(dy * sp.radius))
            } else {
                F3::ZERO
            };
            let lp = sp.pos.add(jitter);
            let to_l = lp.sub(shadow_ro);
            let dist2 = to_l.len_sq();
            let dist = dist2.sqrt();
            let ldir = to_l.mul(1.0 / dist.max(1e-6));
            let cos_ang = (-ldir.dot(sp.dir)).max(0.0);
            if cos_ang > sp.cos_outer {
                let ndl = n.dot(ldir);
                if ndl > 1e-4 && !sc.bvh.occluded(shadow_ro, ldir, dist - 3e-4, &sc.mats, &sc.textures) {
                    let t_spot = ((cos_ang - sp.cos_outer) / (sp.cos_inner - sp.cos_outer).max(1e-5)).clamp(0.0, 1.0);
                    let spot_falloff = t_spot * t_spot * (3.0 - 2.0 * t_spot);
                    let brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                    let li = sp.color.mul(sp.energy * spot_falloff / (4.0 * std::f32::consts::PI * dist2.max(1e-4)));
                    radiance = radiance.add(throughput.mul3(brdf.mul3(li).mul(ndl)));
                }
            }
        }

        // Point lights NEE (distance-culled + backlit subsurface + indirect firefly clamp, matching GPU!)
        if !sc.sky.enabled || bounce < 2 {
            for pt in &sc.points {
                let d2_c = pt.pos.sub(shadow_ro).len_sq();
                if sc.sky.enabled && d2_c > (pt.energy * 12.0).max(120.0) {
                    continue;
                }
                let jitter = if pt.radius > 1e-4 {
                    let z = rng.f32() * 2.0 - 1.0;
                    let phi = rng.f32() * std::f32::consts::TAU;
                    let r = (1.0 - z * z).max(0.0).sqrt();
                    F3(r * phi.cos(), r * phi.sin(), z).mul(pt.radius)
                } else {
                    F3::ZERO
                };
                let to_l = pt.pos.add(jitter).sub(shadow_ro);
                let dist2 = to_l.len_sq();
                let dist = dist2.sqrt();
                let ldir = to_l.mul(1.0 / dist.max(1e-6));
                let ndl = n.dot(ldir);
                if ndl > 1e-4 {
                    if !sc.bvh.occluded(shadow_ro, ldir, dist - 3e-4, &sc.mats, &sc.textures) {
                        let brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                        let li = pt.color.mul(pt.energy / (4.0 * std::f32::consts::PI * dist2.max(1e-4)));
                        let mut contrib = throughput.mul3(brdf.mul3(li).mul(ndl));
                        if !is_primary {
                            let cp = contrib.max_comp();
                            if cp > 2.8 {
                                contrib = contrib.mul(2.8 / cp);
                            }
                        }
                        radiance = radiance.add(contrib);
                    }
                } else if mat.subsurface > 1e-4 && dist < 24.0 {
                    let back_ndl = (-ndl).max(0.0);
                    if back_ndl > 1e-4 && !sc.bvh.occluded(hit_p.add(ldir.mul(1.5e-3)), ldir, dist - 2e-3, &sc.mats, &sc.textures) {
                        let li = pt.color.mul(pt.energy / (4.0 * std::f32::consts::PI * dist2.max(1e-4)));
                        radiance = radiance.add(throughput.mul3(base.mul3(li).mul(mat.subsurface * 0.36 * back_ndl)));
                    }
                }
            }
        }

        // Dielectric Glass / Diamond Refraction branch
        if mat.transmission > 0.5 {
            let eta = if front_face { 1.0 / ior } else { ior };
            let cos_i = v.dot(n).clamp(0.0, 1.0);
            let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
            let r0 = ((1.0 - ior) / (1.0 + ior)).powi(2);
            let fres = r0 + (1.0 - r0) * (1.0 - cos_i).powi(5);
            if sin2_t > 1.0 || rng.f32() < fres {
                rd = n.mul(2.0 * cos_i).sub(v).norm();
                ro = hit_p.add(gn.mul(2e-4));
            } else {
                let cos_t = (1.0 - sin2_t).sqrt();
                rd = rd.mul(eta).add(n.mul(eta * cos_i - cos_t)).norm();
                ro = hit_p.sub(gn.mul(2e-4));
                throughput = throughput.mul3(base);
            }
            last_was_specular = true;
            continue;
        }

        // BSDF Lobe selection: Clearcoat vs Base Specular (GGX VNDF) vs Diffuse
        let (t1, t2) = build_onb(n);
        let ndv = n.dot(v).max(1e-4);
        let r_diel = ((ior - 1.0) / (ior + 1.0)).powi(2).clamp(0.02, 0.2);
        let f0 = F3(
            r_diel * (1.0 - metallic) + base.0 * metallic,
            r_diel * (1.0 - metallic) + base.1 * metallic,
            r_diel * (1.0 - metallic) + base.2 * metallic,
        );
        let f_view = fresnel_schlick(f0, ndv);
        let p_coat = if coat > 1e-3 {
            let cf = 0.04 + 0.96 * (1.0 - ndv).powi(5);
            (coat * cf * 1.4).clamp(0.0, 0.55)
        } else {
            0.0
        };
        let p_spec = (1.0 - p_coat) * (f_view.max_comp().max(metallic)).clamp(0.08, 1.0);
        let xi = rng.f32();

        if xi < p_coat {
            // Clearcoat GGX reflection (gives obsidian wet mirror reflections + crisp electroplated topcoat!)
            let alpha = (coat_rough * coat_rough).max(0.0012);
            let ve = F3(v.dot(t1), v.dot(t2), ndv).norm();
            let h_loc = sample_ggx_vndf(ve, alpha, rng.f32(), rng.f32());
            let h = t1.mul(h_loc.0).add(t2.mul(h_loc.1)).add(n.mul(h_loc.2)).norm();
            let l = h.mul(2.0 * v.dot(h)).sub(v).norm();
            let ndl = n.dot(l);
            if ndl <= 1e-5 {
                break;
            }
            let cf = 0.04 + 0.96 * (1.0 - v.dot(h).max(0.0)).powi(5);
            let g2 = smith_g1(ndl, alpha * alpha);
            let w_coat = (coat * cf * g2 / p_coat.max(1e-4)).min(3.5);
            throughput = throughput.mul(w_coat);
            ro = shadow_ro;
            rd = l;
            last_was_specular = coat_rough < 0.09 || !use_nee_areas;
        } else if xi < p_coat + p_spec {
            // Metallic / Dielectric GGX VNDF reflection
            let alpha = (rough * rough).max(0.0012);
            let ve = F3(v.dot(t1), v.dot(t2), ndv).norm();
            let h_loc = sample_ggx_vndf(ve, alpha, rng.f32(), rng.f32());
            let h = t1.mul(h_loc.0).add(t2.mul(h_loc.1)).add(n.mul(h_loc.2)).norm();
            let l = h.mul(2.0 * v.dot(h)).sub(v).norm();
            let ndl = n.dot(l);
            if ndl <= 1e-5 {
                break;
            }
            let f = fresnel_schlick(f0, v.dot(h).max(0.0));
            let g2 = smith_g1(ndl, alpha * alpha);
            throughput = throughput.mul3(f.mul((g2 / p_spec.max(1e-4)).min(4.0)));
            ro = shadow_ro;
            rd = l;
            last_was_specular = !use_nee_areas;
        } else {
            // Lambertian diffuse bounce
            let p_diff = (1.0 - p_coat - p_spec).max(1e-4);
            let l_loc = sample_cosine_hemisphere(rng.f32(), rng.f32());
            let l = t1.mul(l_loc.0).add(t2.mul(l_loc.1)).add(n.mul(l_loc.2)).norm();
            let kd = F3(1.0 - f_view.0, 1.0 - f_view.1, 1.0 - f_view.2).mul(1.0 - metallic);
            throughput = throughput.mul3(base.mul3(kd).mul((1.0 / p_diff).min(4.0)));
            ro = shadow_ro;
            rd = l;
            last_was_specular = false;
        }

        // Russian roulette termination after bounce 3
        if bounce >= 3 {
            let p = throughput.max_comp().clamp(0.08, 0.95);
            if rng.f32() > p {
                break;
            }
            throughput = throughput.mul(1.0 / p);
        }
    }

    // Integrate 2-step unbiased volumetric valley mist & shadowed God Rays (100% parity with GPU!)
    if sc.sky.enabled && sc.sky.fog_density > 1e-6 {
        let (vol_tr, vol_rad) = integrate_cpu_volume(sc, pri_ro, pri_rd, primary_hit_t, rng);
        radiance = radiance.mul(vol_tr).add(vol_rad);
    }

    // Clamp extreme single-sample fireflies while keeping bright chrome sparkles intact
    let peak = radiance.max_comp();
    if peak > 28.0 {
        radiance = radiance.mul(28.0 / peak);
    }
    (radiance, g_albedo, g_normal, g_depth)
}

/// Museum Porcelain Clay pass with real raytraced cosine-weighted hemisphere ambient occlusion.
fn trace_clay(sc: &PreparedScene, ro: F3, rd: F3, rng: &mut Rng) -> (F3, F3, F3, f32) {
    let Some(hit) = sc.bvh.intersect(ro, rd, f32::INFINITY, &sc.mats, &sc.textures) else {
        return (F3(0.055, 0.060, 0.070), F3(0.055, 0.060, 0.070), F3(0.0, 0.0, 1.0), f32::INFINITY);
    };
    let tri = &sc.bvh.tris[hit.tri_idx];
    let w_bary = 1.0 - hit.u - hit.v;
    let mut n = tri.n0.mul(w_bary).add(tri.n1.mul(hit.u)).add(tri.n2.mul(hit.v)).norm();
    let mut gn = tri.gn;
    if hit.inst_idx != NO_INST {
        let inst = &sc.bvh.tlas_insts[hit.inst_idx as usize];
        n = inst.transform_normal(n);
        gn = inst.transform_normal(gn);
    }
    if rd.dot(gn) > 0.0 { gn = gn.mul(-1.0); }
    if n.dot(gn) < 0.0 { n = n.mul(-1.0); }
    let hit_p = ro.add(rd.mul(hit.t));
    let shadow_ro = hit_p.add(gn.mul(2e-4));

    // Raytraced Ambient Occlusion
    let (t1, t2) = build_onb(n);
    let ao_dist = (sc.cam.pos - sc.cam.target).len() as f32 * 0.14;
    let mut unocc = 0.0f32;
    const AO_RAYS: usize = 4;
    for _ in 0..AO_RAYS {
        let l_loc = sample_cosine_hemisphere(rng.f32(), rng.f32());
        let ldir = t1.mul(l_loc.0).add(t2.mul(l_loc.1)).add(n.mul(l_loc.2)).norm();
        if !sc.bvh.occluded(shadow_ro, ldir, ao_dist, &sc.mats, &sc.textures) {
            unocc += 1.0;
        }
    }
    let ao = unocc / (AO_RAYS as f32);

    // Soft museum key + rim + sky hemisphere fill
    let key_dir = F3(-0.55, -0.60, 0.58).norm();
    let rim_dir = F3(0.65, 0.52, 0.55).norm();
    let key_vis = if !sc.bvh.occluded(shadow_ro, key_dir, ao_dist * 8.0, &sc.mats, &sc.textures) { 1.0 } else { 0.25 };
    let diff = n.dot(key_dir).max(0.0) * 0.85 * key_vis
        + n.dot(rim_dir).max(0.0) * 0.32
        + (0.35 + 0.25 * n.2.clamp(-1.0, 1.0));
    let base = if tri.is_stage {
        F3(0.14, 0.15, 0.17)
    } else {
        F3(0.84, 0.86, 0.89)
    };
    let col = base.mul(diff * (0.28 + 0.72 * ao));
    (col, base, n, hit.t)
}

/// Holographic CAD Wireframe pass: deep reflective obsidian pedestal + glowing luminous platinum edges!
fn trace_wireframe(sc: &PreparedScene, mut ro: F3, mut rd: F3, _rng: &mut Rng) -> (F3, F3, F3, f32) {
    let mut radiance = F3::ZERO;
    let mut weight = 1.0f32;
    let mut g_albedo = F3(0.01, 0.015, 0.025);
    let mut g_normal = F3(0.0, 0.0, 1.0);
    let mut g_depth = f32::INFINITY;

    for bounce in 0..2 {
        let Some(hit) = sc.bvh.intersect(ro, rd, f32::INFINITY, &sc.mats, &sc.textures) else {
            radiance = radiance.add(F3(0.008, 0.013, 0.024).mul(weight));
            break;
        };
        let tri = &sc.bvh.tris[hit.tri_idx];
        let w_bary = 1.0 - hit.u - hit.v;
        let mut n = tri.n0.mul(w_bary).add(tri.n1.mul(hit.u)).add(tri.n2.mul(hit.v)).norm();
        let mut gn = tri.gn;
        if hit.inst_idx != NO_INST {
            let inst = &sc.bvh.tlas_insts[hit.inst_idx as usize];
            n = inst.transform_normal(n);
            gn = inst.transform_normal(gn);
        }
        if rd.dot(gn) > 0.0 { gn = gn.mul(-1.0); }
        if n.dot(gn) < 0.0 { n = n.mul(-1.0); }
        let hit_p = ro.add(rd.mul(hit.t));
        if bounce == 0 {
            g_normal = n;
            g_depth = hit.t;
        }

        if tri.is_stage {
            // Keep obsidian plinth reflective so the glowing wireframe reflects beneath the product!
            let v = rd.mul(-1.0);
            let fres = 0.06 + 0.72 * (1.0 - v.dot(n).max(0.0)).powi(4);
            radiance = radiance.add(F3(0.012, 0.015, 0.022).mul(weight * (1.0 - fres)));
            weight *= fres * 0.88;
            ro = hit_p.add(gn.mul(2e-4));
            rd = n.mul(2.0 * v.dot(n)).sub(v).norm();
            continue;
        }

        // Compute distance to closest real polygon edge (using triangle altitudes from edge_mask!)
        let area2 = tri.e1.cross(tri.e2).len().max(1e-10);
        let len01 = tri.e1.len().max(1e-7);
        let len12 = tri.e2.sub(tri.e1).len().max(1e-7);
        let len20 = tri.e2.len().max(1e-7);
        let mut min_d = f32::INFINITY;
        // edge v0-v1 has opposite barycentric coord v
        if (tri.edge_mask & 1) != 0 { min_d = min_d.min(hit.v * area2 / len01); }
        // edge v1-v2 has opposite barycentric coord w_bary
        if (tri.edge_mask & 2) != 0 { min_d = min_d.min(w_bary * area2 / len12); }
        // edge v2-v0 has opposite barycentric coord u
        if (tri.edge_mask & 4) != 0 { min_d = min_d.min(hit.u * area2 / len20); }

        // Screen-space thickness scaled by hit distance so edges stay crisp at any zoom (even on 150k-tri CAD meshes!)
        let wire_thick = (hit.t * 0.00058).max(1e-5);
        let edge_factor = (1.0 - (min_d / wire_thick)).clamp(0.0, 1.0);
        let edge_glow = edge_factor * edge_factor * (3.0 - 2.0 * edge_factor);

        // Dark obsidian metallic core + glowing ice-platinum wireframe lines
        let fres = (1.0 - (-rd.dot(n)).max(0.0)).powi(3);
        let core_col = F3(0.015, 0.022, 0.036).add(F3(0.04, 0.065, 0.10).mul(fres));
        let wire_col = F3(1.55, 2.05, 2.55);
        let surf = core_col.mul(1.0 - edge_glow).add(wire_col.mul(edge_glow));
        radiance = radiance.add(surf.mul(weight));
        if bounce == 0 {
            g_albedo = surf;
        }
        break;
    }

    (radiance, g_albedo, g_normal, g_depth)
}

/// Global process-level CPU thread cap (`0` = unset, falls back to `FORMA_THREADS` env var or host cores).
static MAX_CPU_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Configure the maximum number of CPU threads used by path tracing & parallel BVH/geometry builds.
/// Pass `None` to clear the explicit cap (still respects `FORMA_THREADS` environment variable).
pub fn set_max_cpu_threads(max_threads: Option<usize>) {
    MAX_CPU_THREADS.store(max_threads.unwrap_or(0), Ordering::Relaxed);
}

/// Return the effective CPU worker thread budget, respecting (in priority order):
/// 1. Explicit `set_max_cpu_threads(Some(n))` (e.g. CLI `--threads N`),
/// 2. `FORMA_THREADS` environment variable,
/// 3. Host `std::thread::available_parallelism()`, clamped to `1..=avail`.
pub fn effective_cpu_threads(fallback: usize) -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = fallback;
        1usize
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let avail = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(fallback)
            .max(1);
        let configured = MAX_CPU_THREADS.load(Ordering::Relaxed);
        if configured >= 1 {
            return configured.min(avail);
        }
        if let Ok(raw) = std::env::var("FORMA_THREADS") {
            if let Ok(parsed) = raw.trim().parse::<usize>() {
                if parsed >= 1 {
                    return parsed.min(avail);
                }
            }
        }
        avail
    }
}

/// Return a concise description of the compute backend that will execute rendering.
pub fn active_compute_backend(device: ComputeDevice) -> String {
    let n_cpu = effective_cpu_threads(4);

    if device == ComputeDevice::Cpu {
        return format!("CPU ({n_cpu} threads)");
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(summary) = crate::gpu_metal::metal_device_summary() {
            if device == ComputeDevice::Auto && n_cpu > 1 {
                return format!("{summary} + {n_cpu} CPU threads (Hybrid All-CPU+GPU)");
            }
            return summary;
        }
        if device == ComputeDevice::Gpu {
            return "Metal GPU unavailable".into();
        }
    }
    format!("CPU ({n_cpu} threads)")
}

/// Pre-built frame geometry, parallel SAH-BVH, lighting, and GPU buffers for zero-bubble
/// multi-frame pipelining and heterogeneous CPU+GPU film rendering!
pub struct PreparedFrame {
    prepared: PreparedScene,
    post_cfg: PostConfig,
    overlays: Vec<crate::studio::TitleOverlay>,
    fade: f32,
    mode: RenderMode,
    #[cfg(target_os = "macos")]
    gpu_nodes: Vec<crate::gpu_metal::GpuBvhNode>,
    #[cfg(target_os = "macos")]
    gpu_tris: Vec<crate::gpu_metal::GpuTri>,
    #[cfg(target_os = "macos")]
    gpu_mats: Vec<crate::gpu_metal::GpuMat>,
    #[cfg(target_os = "macos")]
    gpu_areas: Vec<crate::gpu_metal::GpuAreaLight>,
    #[cfg(target_os = "macos")]
    gpu_spots: Vec<crate::gpu_metal::GpuSpotLight>,
    #[cfg(target_os = "macos")]
    gpu_points: Vec<crate::gpu_metal::GpuPointLight>,
    #[cfg(target_os = "macos")]
    gpu_tex_descs: Vec<crate::gpu_metal::GpuTexDesc>,
    #[cfg(target_os = "macos")]
    gpu_texels: Vec<[u8; 4]>,
    #[cfg(target_os = "macos")]
    gpu_tlas_nodes: Vec<crate::gpu_metal::GpuBvhNode>,
    #[cfg(target_os = "macos")]
    gpu_tlas_insts: Vec<crate::gpu_metal::GpuInstance>,
}

/// Build a reusable `PreparedFrame` (parallel corner normals + parallel SAH-BVH + pre-packed GPU buffers).
pub fn prepare_studio_frame(
    parts: &[(&str, &PolyMesh)],
    studio: &StudioConfig,
    mode: RenderMode,
) -> Result<PreparedFrame, String> {
    let prepared = prepare_scene(parts, studio)?;
    let mut post_cfg = studio.post.clone();
    match mode {
        RenderMode::Pbr => {}
        RenderMode::Clay => {
            post_cfg.streaks_strength = 0.0;
            post_cfg.bloom_strength = 0.0;
            post_cfg.contrast = 1.02;
            post_cfg.exposure = 0.05;
        }
        RenderMode::Wireframe => {
            post_cfg.streaks_strength = 0.0;
            post_cfg.bloom_strength = 0.14;
            post_cfg.bloom_threshold = 1.05;
            post_cfg.denoise = false;
        }
    }
    let overlays = if mode == RenderMode::Pbr {
        studio.overlays.clone()
    } else {
        Vec::new()
    };

    #[cfg(target_os = "macos")]
    let (
        gpu_nodes,
        gpu_tris,
        gpu_mats,
        gpu_areas,
        gpu_spots,
        gpu_points,
        gpu_tex_descs,
        gpu_texels,
        gpu_tlas_nodes,
        gpu_tlas_insts,
    ) = {
        use crate::gpu_metal::{
            GpuAreaLight, GpuBvhNode, GpuInstance, GpuMat, GpuPointLight, GpuSpotLight, GpuTexDesc, GpuTri, NO_TEX,
        };
        let mut gpu_nodes = Vec::with_capacity(prepared.bvh.nodes.len());
        for n in &prepared.bvh.nodes[..prepared.static_node_count] {
            gpu_nodes.push(GpuBvhNode {
                bmin: n.bmin.to_arr(),
                left_or_first: n.left_or_first,
                bmax: n.bmax.to_arr(),
                count: n.count,
            });
        }
        for blas in &prepared.used_blases {
            gpu_nodes.extend_from_slice(&blas.gpu_nodes);
        }

        let mut gpu_tris = Vec::with_capacity(prepared.bvh.tris.len());
        for t in &prepared.bvh.tris[..prepared.static_tri_count] {
            gpu_tris.push(GpuTri {
                p0: t.p0.to_arr(),
                mat_idx: t.mat_idx as u32,
                e1: t.e1.to_arr(),
                edge_mask: t.edge_mask as u32,
                e2: t.e2.to_arr(),
                is_stage: if t.is_stage { 1 } else { 0 },
                n0: t.n0.to_arr(),
                uv0_x: t.uv0[0],
                n1: t.n1.to_arr(),
                uv0_y: t.uv0[1],
                n2: t.n2.to_arr(),
                uv1_x: t.uv1[0],
                gn: t.gn.to_arr(),
                uv1_y: t.uv1[1],
                uv2: t.uv2,
                has_uv: if t.has_uv { 1 } else { 0 },
                _pad: 0,
            });
        }
        for blas in &prepared.used_blases {
            gpu_tris.extend_from_slice(&blas.gpu_tris);
        }

        let gpu_tlas_nodes = prepared
            .bvh
            .tlas_nodes
            .iter()
            .map(|n| GpuBvhNode {
                bmin: n.bmin.to_arr(),
                left_or_first: n.left_or_first,
                bmax: n.bmax.to_arr(),
                count: n.count,
            })
            .collect();
        let gpu_tlas_insts = prepared
            .bvh
            .tlas_insts
            .iter()
            .map(|i| GpuInstance {
                inv_r0: i.inv_r0,
                inv_r1: i.inv_r1,
                inv_r2: i.inv_r2,
                nrm_r0: i.nrm_r0,
                nrm_r1: i.nrm_r1,
                nrm_r2: i.nrm_r2,
                blas_node_base: i.blas_node_base,
                blas_tri_base: i.blas_tri_base,
                blas_mat_base: i.blas_mat_base,
                _pad: 0,
            })
            .collect();

        let gpu_mats = prepared
            .mats
            .iter()
            .map(|m| GpuMat {
                color: m.color,
                emission: m.emission,
                emission_strength: m.emission_strength,
                metallic: m.metallic,
                roughness: m.roughness,
                coat: m.coat,
                coat_roughness: m.coat_roughness,
                ior: m.ior,
                transmission: m.transmission,
                micro_roughness: m.micro_roughness,
                subsurface: m.subsurface,
                shader_id: m.shader,
                shader_scale: m.shader_scale,
                normal_scale: m.normal_scale,
                alpha_cutoff: m.alpha_cutoff,
                base_tex: m.base_color_tex.unwrap_or(NO_TEX),
                norm_tex: m.normal_tex.unwrap_or(NO_TEX),
                mr_tex: m.metallic_roughness_tex.unwrap_or(NO_TEX),
                em_tex: m.emissive_tex.unwrap_or(NO_TEX),
                occ_tex: m.occlusion_tex.unwrap_or(NO_TEX),
                occ_strength: m.occlusion_strength,
                _pad0: 0,
                _pad1: 0,
            })
            .collect();
        let mut gpu_tex_descs = Vec::with_capacity(prepared.textures.len());
        let total_px: usize = prepared.textures.iter().map(|t| (t.width as usize) * (t.height as usize)).sum();
        let mut gpu_texels: Vec<[u8; 4]> = Vec::with_capacity(total_px);
        for t in &prepared.textures {
            let offset = gpu_texels.len() as u32;
            gpu_tex_descs.push(GpuTexDesc {
                offset,
                width: t.width,
                height: t.height,
                flags: if t.is_srgb { 1 } else { 0 },
            });
            for px in t.rgba.chunks_exact(4) {
                gpu_texels.push([px[0], px[1], px[2], px[3]]);
            }
        }
        let gpu_areas = prepared
            .areas
            .iter()
            .map(|a| GpuAreaLight {
                pos: a.pos.to_arr(),
                half_w: a.half_w,
                right: a.right.to_arr(),
                half_h: a.half_h,
                up: a.up.to_arr(),
                area: a.area,
                normal: a.normal.to_arr(),
                strength: a.strength,
                color: a.color.to_arr(),
                flags: (if a.gradient { 1 } else { 0 }) | (if a.camera_visible { 2 } else { 0 }),
            })
            .collect();
        let gpu_spots = prepared
            .spots
            .iter()
            .map(|s| GpuSpotLight {
                pos: s.pos.to_arr(),
                energy: s.energy,
                dir: s.dir.to_arr(),
                cos_outer: s.cos_outer,
                color: s.color.to_arr(),
                cos_inner: s.cos_inner,
                radius: s.radius,
                _p0: 0.0,
                _p1: 0.0,
                _p2: 0.0,
            })
            .collect();
        let gpu_points = prepared
            .points
            .iter()
            .map(|p| GpuPointLight {
                pos: p.pos.to_arr(),
                energy: p.energy,
                color: p.color.to_arr(),
                radius: p.radius,
            })
            .collect();
        (
            gpu_nodes,
            gpu_tris,
            gpu_mats,
            gpu_areas,
            gpu_spots,
            gpu_points,
            gpu_tex_descs,
            gpu_texels,
            gpu_tlas_nodes,
            gpu_tlas_insts,
        )
    };

    Ok(PreparedFrame {
        prepared,
        post_cfg,
        overlays,
        fade: studio.fade,
        mode,
        #[cfg(target_os = "macos")]
        gpu_nodes,
        #[cfg(target_os = "macos")]
        gpu_tris,
        #[cfg(target_os = "macos")]
        gpu_mats,
        #[cfg(target_os = "macos")]
        gpu_areas,
        #[cfg(target_os = "macos")]
        gpu_spots,
        #[cfg(target_os = "macos")]
        gpu_points,
        #[cfg(target_os = "macos")]
        gpu_tex_descs,
        #[cfg(target_os = "macos")]
        gpu_texels,
        #[cfg(target_os = "macos")]
        gpu_tlas_nodes,
        #[cfg(target_os = "macos")]
        gpu_tlas_insts,
    })
}

impl PreparedFrame {
    fn camera_basis(&self, w: usize, h: usize) -> (F3, F3, F3, F3, f32, f32, f32, f32, u32, usize) {
        let cam_pos = F3::from_vec3(self.prepared.cam.pos);
        let cam_tgt = F3::from_vec3(self.prepared.cam.target);
        let cam_fwd = cam_tgt.sub(cam_pos).norm();
        let cam_up_ref = F3::from_vec3(self.prepared.cam.up).norm();
        let cam_right = cam_fwd.cross(cam_up_ref).norm();
        let cam_up = cam_right.cross(cam_fwd).norm();
        let aspect = w as f32 / h as f32;
        let lens = (self.prepared.cam.lens_mm as f32).clamp(12.0, 300.0);
        let half_w = 36.0 / (2.0 * lens);
        let half_h = half_w / aspect;
        let focus_dist = self
            .prepared
            .cam
            .focus_dist
            .map(|d| d as f32)
            .unwrap_or_else(|| cam_tgt.sub(cam_pos).len().max(0.05));
        let lens_radius = if self.prepared.cam.fstop > 0.1 && self.mode == RenderMode::Pbr {
            let phys_r = (lens * 0.001) / (2.0 * self.prepared.cam.fstop as f32);
            phys_r.min(focus_dist * 0.045)
        } else {
            0.0
        };
        let max_bounces = match self.mode {
            RenderMode::Pbr => if self.prepared.sky.enabled { 4 } else { 7 },
            RenderMode::Clay => 1,
            RenderMode::Wireframe => 2,
        };
        (cam_pos, cam_fwd, cam_right, cam_up, half_w, half_h, focus_dist, lens_radius, self.prepared.cam.blades, max_bounces)
    }

    #[cfg(target_os = "macos")]
    fn build_gpu_params(&self, w: usize, h: usize, spp: usize, y_offset: usize, y_count: usize) -> crate::gpu_metal::GpuParams {
        let (cam_pos, cam_fwd, cam_right, cam_up, half_w, half_h, focus_dist, lens_radius, blades, max_bounces) =
            self.camera_basis(w, h);
        let mode_u32 = match self.mode {
            RenderMode::Pbr => 0,
            RenderMode::Clay => 1,
            RenderMode::Wireframe => 2,
        };
        let ao_dist = ((self.prepared.cam.pos - self.prepared.cam.target).len() as f32) * 0.14;
        let sun_dir = F3::from_vec3(self.prepared.sky.sun_dir).norm();
        let sun_cos_rad = self.prepared.sky.sun_radius_deg.clamp(0.1, 15.0).to_radians().cos();
        crate::gpu_metal::GpuParams {
            cam_pos: cam_pos.to_arr(),
            half_w,
            cam_fwd: cam_fwd.to_arr(),
            half_h,
            cam_right: cam_right.to_arr(),
            focus_dist,
            cam_up: cam_up.to_arr(),
            lens_radius,
            world_col: self.prepared.world_col.mul(self.prepared.world_str).to_arr(),
            ao_dist,
            width: w as u32,
            height: h as u32,
            y_offset: y_offset as u32,
            y_count: y_count as u32,
            spp: spp as u32,
            mode: mode_u32,
            max_bounces: max_bounces as u32,
            blades,
            n_areas: self.gpu_areas.len() as u32,
            n_spots: self.gpu_spots.len() as u32,
            n_points: self.gpu_points.len() as u32,
            seed_offset: 1803,
            sun_dir: sun_dir.to_arr(),
            sun_energy: self.prepared.sky.sun_energy,
            sun_color: self.prepared.sky.sun_color,
            sun_cos_rad,
            sky_zenith: self.prepared.sky.zenith,
            sky_clouds: self.prepared.sky.clouds,
            sky_horizon: self.prepared.sky.horizon,
            fog_density: self.prepared.sky.fog_density,
            sky_haze: self.prepared.sky.haze,
            fog_height: self.prepared.sky.fog_height,
            fog_color: self.prepared.sky.fog_color,
            fog_base_z: self.prepared.sky.fog_base_z,
            godrays: self.prepared.sky.godrays,
            godray_g: self.prepared.sky.godray_g,
            time_sec: self.prepared.time_sec,
            sky_enabled: if self.prepared.sky.enabled { 1 } else { 0 },
            hdri_width: self.prepared.hdri.as_ref().map_or(0, |h| h.width),
            hdri_height: self.prepared.hdri.as_ref().map_or(0, |h| h.height),
            hdri_rot_rad: self.prepared.sky.hdri_rot_deg.to_radians(),
            hdri_strength: self.prepared.sky.hdri_strength,
            has_static_bvh: if self.prepared.bvh.has_static { 1 } else { 0 },
            n_tlas_nodes: self.gpu_tlas_nodes.len() as u32,
            _inst_pad0: 0,
            _inst_pad1: 0,
        }
    }

    /// Trace rows `[y_start..y_end]` on `n_threads` CPU cores using dynamic 4-row work stealing
    /// into float4 G-buffers (`hdr`, `albedo`, `normal_depth`) matching Metal GPU layout!
    fn trace_cpu_band_f4(
        &self,
        w: usize,
        h: usize,
        spp: usize,
        y_start: usize,
        y_end: usize,
        n_threads: usize,
    ) -> (Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let rows = y_end.saturating_sub(y_start);
        if rows == 0 {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let (cam_pos, cam_fwd, cam_right, cam_up, half_w, half_h, focus_dist, lens_radius, blades, max_bounces) =
            self.camera_basis(w, h);
        let inv_spp = 1.0 / (spp as f32);
        let prepared = &self.prepared;
        let mode = self.mode;

        let trace_row = |y: usize, h_row: &mut [[f32; 4]], a_row: &mut [[f32; 4]], n_row: &mut [[f32; 4]]| {
            for x in 0..w {
                let mut rng = Rng::new(((y as u64) << 16) ^ (x as u64) ^ 0xA5A5_1806);
                let mut acc_c = F3::ZERO;
                let mut acc_a = F3::ZERO;
                let mut acc_n = F3::ZERO;
                let mut acc_d = 0.0f32;
                let mut hit_cnt = 0u32;
                let jx0 = rng.f32();
                let jy0 = rng.f32();
                for s in 0..spp {
                    let sf = s as f32;
                    let jx = (jx0 + sf * 0.754_877_66).fract();
                    let jy = (jy0 + sf * 0.569_840_3).fract();
                    let ndc_x = ((x as f32 + jx) / w as f32) * 2.0 - 1.0;
                    let ndc_y = 1.0 - ((y as f32 + jy) / h as f32) * 2.0;
                    let base_dir = cam_fwd
                        .add(cam_right.mul(ndc_x * half_w))
                        .add(cam_up.mul(ndc_y * half_h))
                        .norm();
                    let (ro, rd) = if lens_radius > 1e-6 {
                        let focus_pt = cam_pos.add(base_dir.mul(focus_dist / base_dir.dot(cam_fwd).max(0.1)));
                        let (bx, by) = sample_bokeh_disk(blades, rng.f32(), rng.f32());
                        let o = cam_pos.add(cam_right.mul(bx * lens_radius)).add(cam_up.mul(by * lens_radius));
                        (o, focus_pt.sub(o).norm())
                    } else {
                        (cam_pos, base_dir)
                    };
                    let (c, a, n, d) = match mode {
                        RenderMode::Pbr => trace_pbr(prepared, ro, rd, &mut rng, max_bounces),
                        RenderMode::Clay => trace_clay(prepared, ro, rd, &mut rng),
                        RenderMode::Wireframe => trace_wireframe(prepared, ro, rd, &mut rng),
                    };
                    acc_c = acc_c.add(c);
                    acc_a = acc_a.add(a);
                    acc_n = acc_n.add(n);
                    if d.is_finite() {
                        acc_d += d;
                        hit_cnt += 1;
                    }
                }
                let c_out = acc_c.mul(inv_spp);
                let a_out = acc_a.mul(inv_spp);
                let n_out = if acc_n.len_sq() > 1e-12 { acc_n.norm() } else { F3(0.0, 0.0, 1.0) };
                let d_out = if hit_cnt > 0 { acc_d / hit_cnt as f32 } else { f32::INFINITY };
                h_row[x] = [c_out.0, c_out.1, c_out.2, 1.0];
                a_row[x] = [a_out.0, a_out.1, a_out.2, 1.0];
                n_row[x] = [n_out.0, n_out.1, n_out.2, d_out];
            }
        };

        let mut hdr = vec![[0.0f32; 4]; rows * w];
        let mut alb = vec![[0.0f32; 4]; rows * w];
        let mut nrm = vec![[0.0f32; 4]; rows * w];

        #[cfg(not(target_arch = "wasm32"))]
        {
            let workers = n_threads.clamp(1, rows);
            let strip = 4usize;
            let n_strips = rows.div_ceil(strip);
            let next_strip = AtomicUsize::new(0);
            let hdr_ptr = hdr.as_mut_ptr() as usize;
            let alb_ptr = alb.as_mut_ptr() as usize;
            let nrm_ptr = nrm.as_mut_ptr() as usize;
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let next_ref = &next_strip;
                    scope.spawn(move || loop {
                        let si = next_ref.fetch_add(1, Ordering::Relaxed);
                        if si >= n_strips {
                            break;
                        }
                        let r0 = si * strip;
                        let r1 = (r0 + strip).min(rows);
                        for lr in r0..r1 {
                            let off = lr * w;
                            // Disjoint strip ownership guaranteed by unique atomic strip index `si`!
                            let (hr, ar, nr) = unsafe {
                                (
                                    std::slice::from_raw_parts_mut((hdr_ptr as *mut [f32; 4]).add(off), w),
                                    std::slice::from_raw_parts_mut((alb_ptr as *mut [f32; 4]).add(off), w),
                                    std::slice::from_raw_parts_mut((nrm_ptr as *mut [f32; 4]).add(off), w),
                                )
                            };
                            trace_row(y_start + lr, hr, ar, nr);
                        }
                    });
                }
            });
        }

        #[cfg(target_arch = "wasm32")]
        {
            for lr in 0..rows {
                let off = lr * w;
                trace_row(y_start + lr, &mut hdr[off..off + w], &mut alb[off..off + w], &mut nrm[off..off + w]);
            }
        }

        (hdr, alb, nrm)
    }

    fn apply_overlays(&self, rgb: &mut [u8], w: usize, h: usize) {
        for ov in &self.overlays {
            if ov.alpha > 1e-3 {
                draw_title_overlay(rgb, w, h, ov);
            }
        }
    }

    /// Render a full frame purely on Metal GPU (single command buffer, zero float4 readback).
    #[cfg(target_os = "macos")]
    pub fn render_gpu_only(&self, width: usize, height: usize, samples: usize) -> Result<Vec<u8>, String> {
        let w = width.clamp(64, 3840);
        let h = height.clamp(64, 2160);
        let spp = samples.clamp(1, 512);
        let params = self.build_gpu_params(w, h, spp, 0, h);
        let hdri_slice: &[[f32; 4]] = self
            .prepared
            .hdri
            .as_ref()
            .map_or(&[], |e| e.pixels.as_slice());
        let mut rgb = crate::gpu_metal::render_metal_gpu_rgb(
            &self.gpu_nodes,
            &self.gpu_tris,
            &self.gpu_mats,
            &self.gpu_areas,
            &self.gpu_spots,
            &self.gpu_points,
            &self.gpu_tex_descs,
            &self.gpu_texels,
            hdri_slice,
            &self.gpu_tlas_nodes,
            &self.gpu_tlas_insts,
            params,
            &self.post_cfg,
            self.fade,
        )?;
        self.apply_overlays(&mut rgb, w, h);
        Ok(rgb)
    }

    /// Render a full frame on `n_threads` CPU cores, then finish with unified Metal GPU Post-FX
    /// (guaranteeing 100% visual identity with GPU-rendered frames during heterogeneous film rendering!).
    pub fn render_cpu_only(&self, width: usize, height: usize, samples: usize, max_threads: Option<usize>) -> Result<Vec<u8>, String> {
        let w = width.clamp(64, 3840);
        let h = height.clamp(64, 2160);
        let spp = samples.clamp(1, 512);
        let avail = effective_cpu_threads(4);
        let threads = max_threads.unwrap_or(avail).clamp(1, avail);

        let (hdr4, alb4, nrm4) = self.trace_cpu_band_f4(w, h, spp, 0, h, threads);

        #[cfg(target_os = "macos")]
        if let Ok(mut rgb) = crate::gpu_metal::run_metal_postfx_rgb(&hdr4, &alb4, &nrm4, w, h, &self.post_cfg, self.fade) {
            self.apply_overlays(&mut rgb, w, h);
            return Ok(rgb);
        }

        let hdr: Vec<[f32; 3]> = hdr4.iter().map(|v| [v[0], v[1], v[2]]).collect();
        let alb: Vec<[f32; 3]> = alb4.iter().map(|v| [v[0], v[1], v[2]]).collect();
        let nrm: Vec<[f32; 3]> = nrm4.iter().map(|v| [v[0], v[1], v[2]]).collect();
        let dep: Vec<f32> = nrm4.iter().map(|v| v[3]).collect();
        Ok(postprocess_frame(&hdr, &alb, &nrm, &dep, w, h, &self.post_cfg, &self.overlays, self.fade))
    }

    /// True Single-Frame Heterogeneous All-CPU + All-GPU Hybrid Render!
    /// Simultaneously dispatches Metal GPU(s) on `[0..gpu_rows]` and ALL CPU cores on `[gpu_rows..h]`
    /// with automatic self-calibrating load balance, then runs ONE unified Metal GPU Post-FX pass!
    #[cfg(target_os = "macos")]
    pub fn render_hybrid(&self, width: usize, height: usize, samples: usize) -> Result<Vec<u8>, String> {
        let w = width.clamp(64, 3840);
        let h = height.clamp(64, 2160);
        let spp = samples.clamp(1, 512);
        let n_cpu = effective_cpu_threads(1);

        // For tiny thumbnails (< 0.4M ray-samples), pure single-cmd GPU has lowest launch latency
        if n_cpu < 2 || (w * h * spp) < 400_000 {
            return self.render_gpu_only(w, h, spp);
        }

        let permil = HYBRID_CPU_PERMIL.load(Ordering::Relaxed).clamp(35, 550) as usize;
        let cpu_rows = ((h * permil) / 1000).clamp(8, h.saturating_sub(16));
        let gpu_rows = h - cpu_rows;
        let gpu_params = self.build_gpu_params(w, h, spp, cpu_rows, gpu_rows);

        let hdri_slice: &[[f32; 4]] = self
            .prepared
            .hdri
            .as_ref()
            .map_or(&[], |e| e.pixels.as_slice());

        // Dispatch ALL Metal GPUs on [cpu_rows..h] and ALL CPU cores on [0..cpu_rows] simultaneously!
        let (gpu_res, cpu_res) = std::thread::scope(|scope| {
            let gpu_handle = scope.spawn(|| {
                let t0 = Instant::now();
                let r = crate::gpu_metal::trace_metal_band_f4(
                    &self.gpu_nodes,
                    &self.gpu_tris,
                    &self.gpu_mats,
                    &self.gpu_areas,
                    &self.gpu_spots,
                    &self.gpu_points,
                    &self.gpu_tex_descs,
                    &self.gpu_texels,
                    hdri_slice,
                    &self.gpu_tlas_nodes,
                    &self.gpu_tlas_insts,
                    gpu_params,
                );
                (r, t0.elapsed().as_secs_f64().max(1e-4))
            });
            let t0_c = Instant::now();
            // Reserve 1 thread for the Metal command submission wait; saturate all other CPU cores!
            let cpu_workers = n_cpu.saturating_sub(1).max(1);
            let cpu_bufs = self.trace_cpu_band_f4(w, h, spp, 0, cpu_rows, cpu_workers);
            let t_cpu = t0_c.elapsed().as_secs_f64().max(1e-4);
            (gpu_handle.join().unwrap(), (cpu_bufs, t_cpu))
        });

        let (gpu_band_res, t_gpu) = gpu_res;
        let ((mut c_hdr, mut c_alb, mut c_nrm), t_cpu) = cpu_res;
        let (g_hdr, g_alb, g_nrm) = gpu_band_res?;

        // Self-calibrate CPU/GPU work split so subsequent frames converge to zero idle wait!
        let cpu_rate = (cpu_rows as f64) / t_cpu;
        let gpu_rate = (gpu_rows as f64) / t_gpu;
        let ideal = ((cpu_rate / (cpu_rate + gpu_rate)) * 1000.0).clamp(35.0, 550.0);
        let smoothed = ((permil as f64) * 0.45 + ideal * 0.55).round() as u32;
        HYBRID_CPU_PERMIL.store(smoothed.clamp(35, 550), Ordering::Relaxed);

        c_hdr.extend_from_slice(&g_hdr);
        c_alb.extend_from_slice(&g_alb);
        c_nrm.extend_from_slice(&g_nrm);

        let mut rgb = crate::gpu_metal::run_metal_postfx_rgb(&c_hdr, &c_alb, &c_nrm, w, h, &self.post_cfg, self.fade)?;
        self.apply_overlays(&mut rgb, w, h);
        Ok(rgb)
    }

    /// Render this `PreparedFrame` on the requested compute device (`Auto` = All-CPU + All-GPU Hybrid).
    pub fn render(&self, width: usize, height: usize, samples: usize, device: ComputeDevice) -> Result<Vec<u8>, String> {
        #[cfg(target_os = "macos")]
        match device {
            ComputeDevice::Gpu => return self.render_gpu_only(width, height, samples),
            ComputeDevice::Auto => {
                match self.render_hybrid(width, height, samples) {
                    Ok(rgb) => return Ok(rgb),
                    Err(err) => {
                        eprintln!("forma: Metal GPU unavailable ({err}), falling back to multi-threaded CPU");
                    }
                }
            }
            ComputeDevice::Cpu => {}
        }

        #[cfg(not(target_os = "macos"))]
        if device == ComputeDevice::Gpu {
            return Err("GPU compute backend currently supports macOS Metal GPUs; use --device auto or --device cpu on this OS".into());
        }

        self.render_cpu_only(width, height, samples, None)
    }
}

/// Render a full scene (named parts + StudioConfig) to sRGB8 pixel buffer (`w * h * 3`),
/// automatically utilizing ALL available GPUs + ALL CPU cores in hybrid parallel mode!
pub fn render_studio_rgb(
    parts: &[(&str, &PolyMesh)],
    studio: &StudioConfig,
    width: usize,
    height: usize,
    samples: usize,
    mode: RenderMode,
) -> Result<Vec<u8>, String> {
    render_studio_rgb_with_device(parts, studio, width, height, samples, mode, ComputeDevice::Auto)
}

/// Render a full scene (named parts + StudioConfig) to sRGB8 pixel buffer (`w * h * 3`)
/// on the requested compute device (`Auto` = All-CPU + All-GPU hybrid, `Gpu` = GPU only, `Cpu` = CPU only).
pub fn render_studio_rgb_with_device(
    parts: &[(&str, &PolyMesh)],
    studio: &StudioConfig,
    width: usize,
    height: usize,
    samples: usize,
    mode: RenderMode,
    device: ComputeDevice,
) -> Result<Vec<u8>, String> {
    let frame = prepare_studio_frame(parts, studio, mode)?;
    frame.render(width, height, samples, device)
}

/// Render a studio frame directly to PNG bytes (reusing Forma's pure-Rust Deflate PNG encoder!).
pub fn render_studio_png_bytes(
    parts: &[(&str, &PolyMesh)],
    studio: &StudioConfig,
    width: usize,
    height: usize,
    samples: usize,
    mode: RenderMode,
) -> Result<Vec<u8>, String> {
    render_studio_png_bytes_with_device(parts, studio, width, height, samples, mode, ComputeDevice::Auto)
}

/// Render a studio frame directly to PNG bytes on the specified compute device.
pub fn render_studio_png_bytes_with_device(
    parts: &[(&str, &PolyMesh)],
    studio: &StudioConfig,
    width: usize,
    height: usize,
    samples: usize,
    mode: RenderMode,
    device: ComputeDevice,
) -> Result<Vec<u8>, String> {
    let rgb = render_studio_rgb_with_device(parts, studio, width, height, samples, mode, device)?;
    Ok(crate::render::encode_png_rgb(width.clamp(64, 3840) as u32, height.clamp(64, 2160) as u32, &rgb))
}
