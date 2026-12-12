//! Pure-Rust, zero-external-crate ISO 10303-21 STEP (AP203 / AP214 / AP242) B-Rep importer.
//!
//! Parses Part-21 STEP ASCII files (`.step` / `.stp`) into triangulated `PolyMesh` geometry:
//! - Full Part-21 lexer supporting nested lists, `/* ... */` comments, and complex compound entities
//! - Multi-part SolidWorks/CAD assemblies (`NEXT_ASSEMBLY_USAGE_OCCURRENCE`,
//!   `CONTEXT_DEPENDENT_SHAPE_REPRESENTATION`, `ITEM_DEFINED_TRANSFORMATION`, `MAPPED_ITEM`)
//! - AP214/AP242 face/solid colors (`STYLED_ITEM`, `COLOUR_RGB`, `DRAUGHTING_PRE_DEFINED_COLOUR`)
//! - Analytical & NURBS curves (`LINE`, `CIRCLE`, `ELLIPSE`, `POLYLINE`, `B_SPLINE_CURVE`,
//!   `RATIONAL_B_SPLINE_CURVE`, `SURFACE_CURVE`, `SEAM_CURVE`, `TRIMMED_CURVE`)
//! - Analytical & NURBS surfaces (`PLANE`, `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`,
//!   `SPHERICAL_SURFACE`, `TOROIDAL_SURFACE`, `B_SPLINE_SURFACE`, `RATIONAL_B_SPLINE_SURFACE`,
//!   `SURFACE_OF_LINEAR_EXTRUSION`, `SURFACE_OF_REVOLUTION`, plus `FACETED_BREP`)
//! - 2D outer+inner hole bridging and ear-clip triangulation (preserves mounting holes cleanly)

use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};
use std::f64::consts::{PI, TAU};

const MAX_STEP_BYTES: usize = 512 * 1024 * 1024;
const MAX_STEP_FACES: usize = 3_000_000;
const CIRCLE_SEGS_FULL: usize = 32;
const NURBS_CURVE_MAX_SEGS: usize = 48;
const NURBS_SURF_MAX_DIV: usize = 20;

// ============================================================================
// 1. ISO 10303-21 Part-21 AST & Parser
// ============================================================================

#[derive(Debug, Clone)]
enum StepVal {
    Ref(u64),
    Real(f64),
    Int(i64),
    Str(String),
    Enum(String),
    Null,
    Derived,
    List(Vec<StepVal>),
    Typed(#[allow(dead_code)] String, Box<StepVal>),
}

impl StepVal {
    fn as_ref(&self) -> Option<u64> {
        match self {
            StepVal::Ref(id) => Some(*id),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            StepVal::Real(v) => Some(*v),
            StepVal::Int(v) => Some(*v as f64),
            StepVal::Typed(_, inner) => inner.as_f64(),
            StepVal::List(v) if v.len() == 1 => v[0].as_f64(),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            StepVal::Int(v) => Some(*v),
            StepVal::Real(v) => Some(*v as i64),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            StepVal::Enum(s) => match s.as_str() {
                "T" | "TRUE" => Some(true),
                "F" | "FALSE" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            StepVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_list(&self) -> Option<&[StepVal]> {
        match self {
            StepVal::List(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_ref_list(&self) -> Vec<u64> {
        match self {
            StepVal::List(items) => items.iter().filter_map(|v| v.as_ref()).collect(),
            StepVal::Ref(id) => vec![*id],
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
struct StepEntity {
    /// Primary type name (uppercase). For complex entities, holds the first or most specific type.
    kind: String,
    /// Arguments for simple entities; empty for complex entities.
    args: Vec<StepVal>,
    /// Sub-parts for complex compound entities `(TYPE1(...) TYPE2(...))`.
    parts: Vec<(String, Vec<StepVal>)>,
}

impl StepEntity {
    fn has_type(&self, name: &str) -> bool {
        if self.kind == name {
            return true;
        }
        self.parts.iter().any(|(k, _)| k == name)
    }

    fn part_args(&self, name: &str) -> Option<&[StepVal]> {
        if self.kind == name && !self.args.is_empty() {
            return Some(&self.args);
        }
        for (k, a) in &self.parts {
            if k == name {
                return Some(a.as_slice());
            }
        }
        if self.kind == name {
            return Some(&self.args);
        }
        None
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else if b == b'/' && self.pos + 1 < self.bytes.len() && self.bytes[self.pos + 1] == b'*' {
                self.pos += 2;
                while self.pos + 1 < self.bytes.len() {
                    if self.bytes[self.pos] == b'*' && self.bytes[self.pos + 1] == b'/' {
                        self.pos += 2;
                        break;
                    }
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_ident(&mut self) -> String {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .unwrap_or("")
            .to_ascii_uppercase()
    }

    fn parse_u64(&mut self) -> Option<u64> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        std::str::from_utf8(&self.bytes[start..self.pos]).ok()?.parse().ok()
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.bump() != Some(b'\'') {
            return Err("expected STEP string quote".into());
        }
        let mut out = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'\'' {
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b'\'' {
                    out.push(b'\'');
                    self.pos += 1;
                } else {
                    break;
                }
            } else if b == b'\r' || b == b'\n' {
                // ISO 10303-21 Section 7.3.3.2: line-wrap newlines inside strings are non-semantic
                continue;
            } else {
                out.push(b);
            }
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    fn parse_val(&mut self) -> Result<StepVal, String> {
        let Some(b) = self.peek() else {
            return Err("unexpected EOF in STEP value".into());
        };
        match b {
            b'#' => {
                self.pos += 1;
                let id = self.parse_u64().ok_or("expected integer after '#'")?;
                Ok(StepVal::Ref(id))
            }
            b'\'' => Ok(StepVal::Str(self.parse_string()?)),
            b'$' => {
                self.pos += 1;
                Ok(StepVal::Null)
            }
            b'*' => {
                self.pos += 1;
                Ok(StepVal::Derived)
            }
            b'(' => Ok(StepVal::List(self.parse_arg_list()?)),
            b'.' => {
                // Either enum `.T.` / `.MILLI.` OR leading-dot float `.5`
                if self.pos + 1 < self.bytes.len() && self.bytes[self.pos + 1].is_ascii_digit() {
                    self.parse_number()
                } else {
                    self.pos += 1;
                    let start = self.pos;
                    while self.pos < self.bytes.len() && self.bytes[self.pos] != b'.' {
                        self.pos += 1;
                    }
                    let name = std::str::from_utf8(&self.bytes[start..self.pos])
                        .unwrap_or("")
                        .to_ascii_uppercase();
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
                        self.pos += 1;
                    }
                    Ok(StepVal::Enum(name))
                }
            }
            b'+' | b'-' | b'0'..=b'9' => self.parse_number(),
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                let ident = self.parse_ident();
                if self.peek() == Some(b'(') {
                    let args = self.parse_arg_list()?;
                    let inner = if args.len() == 1 {
                        args.into_iter().next().unwrap()
                    } else {
                        StepVal::List(args)
                    };
                    Ok(StepVal::Typed(ident, Box::new(inner)))
                } else {
                    Ok(StepVal::Enum(ident))
                }
            }
            other => Err(format!("unexpected STEP token byte 0x{other:02x} at offset {}", self.pos)),
        }
    }

    fn parse_number(&mut self) -> Result<StepVal, String> {
        self.skip_ws();
        let start = self.pos;
        if self.pos < self.bytes.len() && (self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            is_float = true;
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos < self.bytes.len() && (self.bytes[self.pos] == b'e' || self.bytes[self.pos] == b'E') {
            is_float = true;
            self.pos += 1;
            if self.pos < self.bytes.len() && (self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-') {
                self.pos += 1;
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("0");
        if is_float {
            let v: f64 = raw.parse().map_err(|e| format!("invalid STEP float '{raw}': {e}"))?;
            Ok(StepVal::Real(v))
        } else {
            let v: i64 = raw.parse().map_err(|e| format!("invalid STEP int '{raw}': {e}"))?;
            Ok(StepVal::Int(v))
        }
    }

    fn parse_arg_list(&mut self) -> Result<Vec<StepVal>, String> {
        if self.peek() != Some(b'(') {
            return Err("expected '(' in STEP argument list".into());
        }
        self.pos += 1;
        let mut items = Vec::new();
        loop {
            match self.peek() {
                Some(b')') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => {
                    items.push(self.parse_val()?);
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    }
                }
                None => return Err("unterminated '(' in STEP argument list".into()),
            }
        }
        Ok(items)
    }

    fn skip_to_semicolon(&mut self) {
        let mut in_str = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'\'' {
                if in_str && self.pos < self.bytes.len() && self.bytes[self.pos] == b'\'' {
                    self.pos += 1;
                } else {
                    in_str = !in_str;
                }
            } else if !in_str && b == b';' {
                break;
            }
        }
    }
}

fn parse_step_entities(text: &str) -> Result<HashMap<u64, StepEntity>, String> {
    // Locate DATA; section cleanly (case-insensitive)
    let upper = text.to_ascii_uppercase();
    let data_start = upper
        .find("DATA;")
        .map(|i| i + 5)
        .unwrap_or(0);
    let data_slice = &text[data_start..];
    let mut p = Parser::new(data_slice);
    let mut map: HashMap<u64, StepEntity> = HashMap::with_capacity(4096);

    while let Some(b) = p.peek() {
        if b == b'#' {
            p.pos += 1;
            let Some(id) = p.parse_u64() else {
                p.skip_to_semicolon();
                continue;
            };
            if p.peek() != Some(b'=') {
                p.skip_to_semicolon();
                continue;
            }
            p.pos += 1;
            match p.peek() {
                Some(b'(') => {
                    // Complex compound entity: `(TYPE1(...) TYPE2(...))`
                    p.pos += 1;
                    let mut parts = Vec::new();
                    while let Some(cb) = p.peek() {
                        if cb == b')' {
                            p.pos += 1;
                            break;
                        }
                        if cb.is_ascii_alphabetic() || cb == b'_' {
                            let kind = p.parse_ident();
                            let args = if p.peek() == Some(b'(') {
                                p.parse_arg_list().unwrap_or_default()
                            } else {
                                Vec::new()
                            };
                            parts.push((kind, args));
                        } else {
                            p.pos += 1;
                        }
                    }
                    if p.peek() == Some(b';') {
                        p.pos += 1;
                    } else {
                        p.skip_to_semicolon();
                    }
                    if !parts.is_empty() {
                        // Pick most informative geometric/unit primary type if present
                        let primary = parts
                            .iter()
                            .find(|(k, _)| {
                                matches!(
                                    k.as_str(),
                                    "B_SPLINE_SURFACE"
                                        | "B_SPLINE_SURFACE_WITH_KNOTS"
                                        | "B_SPLINE_CURVE"
                                        | "B_SPLINE_CURVE_WITH_KNOTS"
                                        | "BEZIER_CURVE"
                                        | "BEZIER_SURFACE"
                                        | "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"
                                        | "SI_UNIT"
                                        | "CONVERSION_BASED_UNIT"
                                )
                            })
                            .map(|(k, _)| k.clone())
                            .unwrap_or_else(|| parts[0].0.clone());
                        map.insert(
                            id,
                            StepEntity {
                                kind: primary,
                                args: Vec::new(),
                                parts,
                            },
                        );
                    }
                }
                Some(cb) if cb.is_ascii_alphabetic() || cb == b'_' => {
                    let kind = p.parse_ident();
                    let args = if p.peek() == Some(b'(') {
                        match p.parse_arg_list() {
                            Ok(a) => a,
                            Err(_) => {
                                p.skip_to_semicolon();
                                continue;
                            }
                        }
                    } else {
                        Vec::new()
                    };
                    if p.peek() == Some(b';') {
                        p.pos += 1;
                    } else {
                        p.skip_to_semicolon();
                    }
                    map.insert(
                        id,
                        StepEntity {
                            kind,
                            args,
                            parts: Vec::new(),
                        },
                    );
                }
                _ => {
                    p.skip_to_semicolon();
                }
            }
        } else if b.is_ascii_alphabetic() {
            let word = p.parse_ident();
            if word == "ENDSEC" || word == "END" {
                break;
            }
            p.skip_to_semicolon();
        } else {
            p.pos += 1;
        }
    }
    Ok(map)
}

// ============================================================================
// 2. 3D Rigid Transforms & Frames
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct Frame3 {
    origin: Vec3,
    x: Vec3,
    y: Vec3,
    z: Vec3,
}

impl Frame3 {
    fn identity() -> Self {
        Self {
            origin: Vec3::ZERO,
            x: Vec3::X,
            y: Vec3::Y,
            z: Vec3::Z,
        }
    }

    fn to_world(&self, lx: f64, ly: f64, lz: f64) -> Vec3 {
        self.origin + self.x * lx + self.y * ly + self.z * lz
    }

    fn to_local(&self, p: Vec3) -> Vec3 {
        let d = p - self.origin;
        Vec3::new(d.dot(self.x), d.dot(self.y), d.dot(self.z))
    }

    fn to_mat4(&self) -> [[f64; 4]; 4] {
        [
            [self.x.x, self.y.x, self.z.x, self.origin.x],
            [self.x.y, self.y.y, self.z.y, self.origin.y],
            [self.x.z, self.y.z, self.z.z, self.origin.z],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    fn inverse_mat4(&self) -> [[f64; 4]; 4] {
        let ox = -self.origin.dot(self.x);
        let oy = -self.origin.dot(self.y);
        let oz = -self.origin.dot(self.z);
        [
            [self.x.x, self.x.y, self.x.z, ox],
            [self.y.x, self.y.y, self.y.z, oy],
            [self.z.x, self.z.y, self.z.z, oz],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }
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

fn mat4_pt(m: &[[f64; 4]; 4], p: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
        m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
        m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
    )
}

fn ortho_basis_from_z(z_in: Vec3, x_hint: Option<Vec3>) -> (Vec3, Vec3, Vec3) {
    let z = if z_in.len_sq() > 1e-20 { z_in.normalized() } else { Vec3::Z };
    let x = if let Some(xh) = x_hint {
        let proj = xh - z * xh.dot(z);
        if proj.len_sq() > 1e-20 {
            proj.normalized()
        } else {
            let fb = if z.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            fb.cross(z).normalized()
        }
    } else {
        let fb = if z.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        (fb - z * fb.dot(z)).normalized()
    };
    let y = z.cross(x).normalized();
    (x, y, z)
}

// ============================================================================
// 3. STEP Entity Queries & NURBS Evaluators
// ============================================================================

struct StepDoc {
    entities: HashMap<u64, StepEntity>,
    item_colors: HashMap<u64, [f32; 4]>,
}

impl StepDoc {
    fn new(entities: HashMap<u64, StepEntity>) -> Self {
        let mut doc = Self {
            entities,
            item_colors: HashMap::new(),
        };
        doc.build_color_index();
        doc
    }

    fn get(&self, id: u64) -> Option<&StepEntity> {
        self.entities.get(&id)
    }

    fn cartesian_point(&self, id: u64) -> Option<Vec3> {
        let e = self.get(id)?;
        let args = e.part_args("CARTESIAN_POINT")?;
        let coords = args.get(1)?.as_list()?;
        let x = coords.first()?.as_f64()?;
        let y = coords.get(1)?.as_f64()?;
        let z = coords.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0);
        if x.is_finite() && y.is_finite() && z.is_finite() {
            Some(Vec3::new(x, y, z))
        } else {
            None
        }
    }

    fn vertex_point(&self, id: u64) -> Option<Vec3> {
        let e = self.get(id)?;
        if let Some(args) = e.part_args("VERTEX_POINT") {
            let cp = args.get(1)?.as_ref()?;
            return self.cartesian_point(cp);
        }
        self.cartesian_point(id)
    }

    fn direction(&self, id: u64) -> Option<Vec3> {
        let e = self.get(id)?;
        let args = e.part_args("DIRECTION")?;
        let coords = args.get(1)?.as_list()?;
        let x = coords.first()?.as_f64()?;
        let y = coords.get(1)?.as_f64()?;
        let z = coords.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let v = Vec3::new(x, y, z);
        if v.len_sq() > 1e-24 {
            Some(v.normalized())
        } else {
            None
        }
    }

    fn vector(&self, id: u64) -> Option<Vec3> {
        let e = self.get(id)?;
        let args = e.part_args("VECTOR")?;
        let d = self.direction(args.get(1)?.as_ref()?)?;
        let mag = args.get(2).and_then(|v| v.as_f64()).unwrap_or(1.0);
        Some(d * mag)
    }

    fn axis2_placement(&self, id: u64) -> Option<Frame3> {
        let e = self.get(id)?;
        let args = e.part_args("AXIS2_PLACEMENT_3D")?;
        let origin = args.get(1).and_then(|v| v.as_ref()).and_then(|r| self.cartesian_point(r))?;
        let z_dir = args
            .get(2)
            .and_then(|v| v.as_ref())
            .and_then(|r| self.direction(r))
            .unwrap_or(Vec3::Z);
        let x_hint = args.get(3).and_then(|v| v.as_ref()).and_then(|r| self.direction(r));
        let (x, y, z) = ortho_basis_from_z(z_dir, x_hint);
        Some(Frame3 { origin, x, y, z })
    }

    fn axis1_placement(&self, id: u64) -> Option<(Vec3, Vec3)> {
        let e = self.get(id)?;
        let args = e.part_args("AXIS1_PLACEMENT")?;
        let origin = args.get(1).and_then(|v| v.as_ref()).and_then(|r| self.cartesian_point(r))?;
        let z_dir = args
            .get(2)
            .and_then(|v| v.as_ref())
            .and_then(|r| self.direction(r))
            .unwrap_or(Vec3::Z);
        Some((origin, z_dir.normalized()))
    }

    fn resolve_colour(&self, id: u64, depth: usize) -> Option<[f32; 4]> {
        if depth > 8 {
            return None;
        }
        let e = self.get(id)?;
        if let Some(args) = e.part_args("COLOUR_RGB") {
            let r = args.get(1)?.as_f64()? as f32;
            let g = args.get(2)?.as_f64()? as f32;
            let b = args.get(3)?.as_f64()? as f32;
            return Some([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0]);
        }
        if let Some(args) = e.part_args("DRAUGHTING_PRE_DEFINED_COLOUR") {
            let name = args.first()?.as_str()?.to_ascii_lowercase();
            let c = match name.as_str() {
                "black" => [0.12, 0.12, 0.14, 1.0],
                "white" => [0.95, 0.95, 0.95, 1.0],
                "red" => [0.85, 0.18, 0.18, 1.0],
                "green" => [0.18, 0.72, 0.28, 1.0],
                "blue" => [0.18, 0.42, 0.85, 1.0],
                "yellow" => [0.92, 0.82, 0.18, 1.0],
                "cyan" => [0.18, 0.78, 0.85, 1.0],
                "magenta" => [0.82, 0.22, 0.78, 1.0],
                _ => return None,
            };
            return Some(c);
        }
        // Traverse presentation/style wrapper chains
        let child_refs: Vec<u64> = match e.kind.as_str() {
            "PRESENTATION_STYLE_ASSIGNMENT" => e.args.first().map(|v| v.as_ref_list()).unwrap_or_default(),
            "SURFACE_STYLE_USAGE" => e.args.get(1).and_then(|v| v.as_ref()).into_iter().collect(),
            "SURFACE_SIDE_STYLE" => e.args.get(1).map(|v| v.as_ref_list()).unwrap_or_default(),
            "SURFACE_STYLE_FILL_AREA" => e.args.first().and_then(|v| v.as_ref()).into_iter().collect(),
            "FILL_AREA_STYLE" => e.args.get(1).map(|v| v.as_ref_list()).unwrap_or_default(),
            "FILL_AREA_STYLE_COLOUR" => e.args.get(1).and_then(|v| v.as_ref()).into_iter().collect(),
            "SURFACE_STYLE_RENDERING_WITH_PROPERTIES" | "SURFACE_STYLE_RENDERING" => {
                e.args.get(1).and_then(|v| v.as_ref()).into_iter().collect()
            }
            _ => Vec::new(),
        };
        for r in child_refs {
            if let Some(c) = self.resolve_colour(r, depth + 1) {
                return Some(c);
            }
        }
        None
    }

    fn build_color_index(&mut self) {
        let styled_items: Vec<(Vec<u64>, u64)> = self
            .entities
            .values()
            .filter(|e| e.kind == "STYLED_ITEM" || e.kind == "OVER_RIDING_STYLED_ITEM")
            .filter_map(|e| {
                let styles = e.args.get(1)?.as_ref_list();
                let item = e.args.get(2)?.as_ref()?;
                Some((styles, item))
            })
            .collect();
        for (styles, item_id) in styled_items {
            for sid in styles {
                if let Some(c) = self.resolve_colour(sid, 0) {
                    self.item_colors.entry(item_id).or_insert(c);
                    break;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Curve Sampling
    // ------------------------------------------------------------------------

    fn sample_nurbs_curve(&self, curve_id: u64) -> Option<Vec<Vec3>> {
        let e = self.get(curve_id)?;
        let b_args = e
            .part_args("B_SPLINE_CURVE_WITH_KNOTS")
            .or_else(|| e.part_args("B_SPLINE_CURVE"))
            .or_else(|| e.part_args("BEZIER_CURVE"))
            .or_else(|| e.part_args("QUASI_UNIFORM_CURVE"))
            .or_else(|| e.part_args("UNIFORM_CURVE"))?;

        // In simple B_SPLINE_CURVE_WITH_KNOTS: args = (name, degree, ctrl_pts, form, closed, self_int, mults, knots, spec)
        // In compound entity: B_SPLINE_CURVE(degree, ctrl_pts, form, closed, self_int) + B_SPLINE_CURVE_WITH_KNOTS(mults, knots, spec)
        let (degree, ctrl_refs, mults_opt, knots_opt) = if e.parts.is_empty() {
            let deg = b_args.get(1)?.as_i64()? as usize;
            let ctrls = b_args.get(2)?.as_ref_list();
            let mults = b_args.get(6).and_then(|v| v.as_list()).map(|l| {
                l.iter().filter_map(|x| x.as_i64().map(|n| n.max(1) as usize)).collect::<Vec<_>>()
            });
            let knots = b_args.get(7).and_then(|v| v.as_list()).map(|l| {
                l.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>()
            });
            (deg, ctrls, mults, knots)
        } else {
            let bc = e.part_args("B_SPLINE_CURVE")?;
            let deg = bc.first()?.as_i64()? as usize;
            let ctrls = bc.get(1)?.as_ref_list();
            let (mults, knots) = if let Some(bk) = e.part_args("B_SPLINE_CURVE_WITH_KNOTS") {
                let m = bk.first().and_then(|v| v.as_list()).map(|l| {
                    l.iter().filter_map(|x| x.as_i64().map(|n| n.max(1) as usize)).collect::<Vec<_>>()
                });
                let k = bk.get(1).and_then(|v| v.as_list()).map(|l| {
                    l.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>()
                });
                (m, k)
            } else {
                (None, None)
            };
            (deg, ctrls, mults, knots)
        };

        let ctrl_pts: Vec<Vec3> = ctrl_refs.iter().filter_map(|&id| self.cartesian_point(id)).collect();
        if ctrl_pts.len() < 2 {
            return None;
        }
        let weights: Vec<f64> = if let Some(rw) = e.part_args("RATIONAL_B_SPLINE_CURVE") {
            let w_list = if e.parts.is_empty() {
                rw.last().and_then(|v| v.as_list())
            } else {
                rw.first().and_then(|v| v.as_list())
            };
            let ws: Vec<f64> = w_list
                .map(|l| l.iter().filter_map(|x| x.as_f64()).collect())
                .unwrap_or_default();
            if ws.len() == ctrl_pts.len() {
                ws
            } else {
                vec![1.0; ctrl_pts.len()]
            }
        } else {
            vec![1.0; ctrl_pts.len()]
        };

        let deg = degree.min(ctrl_pts.len() - 1).max(1);
        let full_knots = expand_knots(ctrl_pts.len(), deg, mults_opt.as_deref(), knots_opt.as_deref());
        let t_min = full_knots[deg];
        let t_max = full_knots[ctrl_pts.len()];
        if !(t_max > t_min) {
            return Some(ctrl_pts);
        }
        let n_steps = (ctrl_pts.len() * 4).clamp(8, NURBS_CURVE_MAX_SEGS);
        let mut pts = Vec::with_capacity(n_steps + 1);
        for i in 0..=n_steps {
            let t = t_min + (t_max - t_min) * (i as f64 / n_steps as f64);
            pts.push(eval_nurbs_curve(&ctrl_pts, &weights, deg, &full_knots, t));
        }
        Some(pts)
    }

    fn sample_curve_between(&self, curve_id: u64, p_start: Vec3, p_end: Vec3, same_sense: bool) -> Vec<Vec3> {
        let Some(e) = self.get(curve_id) else {
            return vec![p_start, p_end];
        };
        match e.kind.as_str() {
            "LINE" => vec![p_start, p_end],
            "SURFACE_CURVE" | "SEAM_CURVE" | "INTERSECTION_CURVE" => {
                if let Some(c3d) = e.args.get(1).and_then(|v| v.as_ref()) {
                    return self.sample_curve_between(c3d, p_start, p_end, same_sense);
                }
                vec![p_start, p_end]
            }
            "TRIMMED_CURVE" => {
                if let Some(base_c) = e.args.get(1).and_then(|v| v.as_ref()) {
                    return self.sample_curve_between(base_c, p_start, p_end, same_sense);
                }
                vec![p_start, p_end]
            }
            "POLYLINE" => {
                let mut pts: Vec<Vec3> = e
                    .args
                    .get(1)
                    .map(|v| v.as_ref_list())
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|id| self.cartesian_point(id))
                    .collect();
                if pts.len() >= 2 {
                    if !same_sense {
                        pts.reverse();
                    }
                    pts[0] = p_start;
                    *pts.last_mut().unwrap() = p_end;
                    return pts;
                }
                vec![p_start, p_end]
            }
            "CIRCLE" => {
                let Some(frame) = e.args.get(1).and_then(|v| v.as_ref()).and_then(|id| self.axis2_placement(id)) else {
                    return vec![p_start, p_end];
                };
                let Some(radius) = e.args.get(2).and_then(|v| v.as_f64()) else {
                    return vec![p_start, p_end];
                };
                if radius <= 1e-12 {
                    return vec![p_start, p_end];
                }
                let ls = frame.to_local(p_start);
                let le = frame.to_local(p_end);
                let a0 = ls.y.atan2(ls.x);
                let a1 = le.y.atan2(le.x);
                let is_full = (p_start - p_end).len() <= (radius * 1e-4).max(1e-6);
                let delta = if is_full {
                    if same_sense { TAU } else { -TAU }
                } else if same_sense {
                    let mut d = (a1 - a0).rem_euclid(TAU);
                    if d < 1e-7 {
                        d = TAU;
                    }
                    d
                } else {
                    let mut d = (a0 - a1).rem_euclid(TAU);
                    if d < 1e-7 {
                        d = TAU;
                    }
                    -d
                };
                let n = ((delta.abs() / TAU) * CIRCLE_SEGS_FULL as f64).ceil() as usize;
                let n = n.clamp(4, CIRCLE_SEGS_FULL);
                let mut pts = Vec::with_capacity(n + 1);
                pts.push(p_start);
                for i in 1..n {
                    let th = a0 + delta * (i as f64 / n as f64);
                    pts.push(frame.to_world(radius * th.cos(), radius * th.sin(), 0.0));
                }
                pts.push(p_end);
                pts
            }
            "ELLIPSE" => {
                let Some(frame) = e.args.get(1).and_then(|v| v.as_ref()).and_then(|id| self.axis2_placement(id)) else {
                    return vec![p_start, p_end];
                };
                let Some(ra) = e.args.get(2).and_then(|v| v.as_f64()) else {
                    return vec![p_start, p_end];
                };
                let Some(rb) = e.args.get(3).and_then(|v| v.as_f64()) else {
                    return vec![p_start, p_end];
                };
                if ra <= 1e-12 || rb <= 1e-12 {
                    return vec![p_start, p_end];
                }
                let ls = frame.to_local(p_start);
                let le = frame.to_local(p_end);
                let a0 = (ls.y / rb).atan2(ls.x / ra);
                let a1 = (le.y / rb).atan2(le.x / ra);
                let is_full = (p_start - p_end).len() <= (ra.max(rb) * 1e-4).max(1e-6);
                let delta = if is_full {
                    if same_sense { TAU } else { -TAU }
                } else if same_sense {
                    let mut d = (a1 - a0).rem_euclid(TAU);
                    if d < 1e-7 {
                        d = TAU;
                    }
                    d
                } else {
                    let mut d = (a0 - a1).rem_euclid(TAU);
                    if d < 1e-7 {
                        d = TAU;
                    }
                    -d
                };
                let n = ((delta.abs() / TAU) * CIRCLE_SEGS_FULL as f64).ceil() as usize;
                let n = n.clamp(4, CIRCLE_SEGS_FULL);
                let mut pts = Vec::with_capacity(n + 1);
                pts.push(p_start);
                for i in 1..n {
                    let th = a0 + delta * (i as f64 / n as f64);
                    pts.push(frame.to_world(ra * th.cos(), rb * th.sin(), 0.0));
                }
                pts.push(p_end);
                pts
            }
            _ if e.has_type("B_SPLINE_CURVE")
                || e.has_type("B_SPLINE_CURVE_WITH_KNOTS")
                || e.has_type("BEZIER_CURVE")
                || e.has_type("QUASI_UNIFORM_CURVE")
                || e.has_type("UNIFORM_CURVE") =>
            {
                let Some(mut pts) = self.sample_nurbs_curve(curve_id) else {
                    return vec![p_start, p_end];
                };
                if pts.len() < 2 {
                    return vec![p_start, p_end];
                }
                // Match direction to (p_start -> p_end)
                let d_fwd = (pts[0] - p_start).len_sq() + (*pts.last().unwrap() - p_end).len_sq();
                let d_rev = (pts[0] - p_end).len_sq() + (*pts.last().unwrap() - p_start).len_sq();
                if (!same_sense && d_rev <= d_fwd * 1.05) || d_rev < d_fwd * 0.25 {
                    pts.reverse();
                }
                // Trim to closest sub-span if curve is longer than edge endpoints
                let s_idx = pts
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        (**a - p_start)
                            .len_sq()
                            .partial_cmp(&(**b - p_start).len_sq())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let e_idx = pts
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        (**a - p_end)
                            .len_sq()
                            .partial_cmp(&(**b - p_end).len_sq())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(i, _)| i)
                    .unwrap_or(pts.len() - 1);
                let mut sub = if s_idx < e_idx && (e_idx - s_idx) >= 1 {
                    pts[s_idx..=e_idx].to_vec()
                } else {
                    pts
                };
                sub[0] = p_start;
                *sub.last_mut().unwrap() = p_end;
                sub
            }
            _ => vec![p_start, p_end],
        }
    }

    fn extract_loop_points(&self, loop_id: u64, loop_orientation: bool) -> Vec<Vec3> {
        let Some(le) = self.get(loop_id) else {
            return Vec::new();
        };
        if le.kind == "POLY_LOOP" {
            let mut pts: Vec<Vec3> = le
                .args
                .get(1)
                .map(|v| v.as_ref_list())
                .unwrap_or_default()
                .into_iter()
                .filter_map(|id| self.cartesian_point(id))
                .collect();
            if !loop_orientation {
                pts.reverse();
            }
            return dedup_closed_loop(pts);
        }
        if le.kind != "EDGE_LOOP" {
            return Vec::new();
        }
        let oe_ids = le.args.get(1).map(|v| v.as_ref_list()).unwrap_or_default();
        let mut pts: Vec<Vec3> = Vec::new();
        for oe_id in oe_ids {
            let Some(oe) = self.get(oe_id) else { continue };
            let (ec_id, oe_orient) = if oe.kind == "ORIENTED_EDGE" {
                let Some(ec) = oe.args.get(3).and_then(|v| v.as_ref()) else { continue };
                let ori = oe.args.get(4).and_then(|v| v.as_bool()).unwrap_or(true);
                (ec, ori)
            } else if oe.kind == "EDGE_CURVE" {
                (oe_id, true)
            } else {
                continue;
            };
            let Some(ec) = self.get(ec_id) else { continue };
            let Some(v1) = ec.args.get(1).and_then(|v| v.as_ref()).and_then(|id| self.vertex_point(id)) else {
                continue;
            };
            let Some(v2) = ec.args.get(2).and_then(|v| v.as_ref()).and_then(|id| self.vertex_point(id)) else {
                continue;
            };
            let curve_id = ec.args.get(3).and_then(|v| v.as_ref());
            let ec_sense = ec.args.get(4).and_then(|v| v.as_bool()).unwrap_or(true);
            let mut seg = if let Some(cid) = curve_id {
                self.sample_curve_between(cid, v1, v2, ec_sense)
            } else {
                vec![v1, v2]
            };
            if !oe_orient {
                seg.reverse();
            }
            // Append segment without duplicating the shared junction vertex
            for (k, p) in seg.into_iter().enumerate() {
                if k == 0 && pts.last().is_some_and(|prev| (*prev - p).len_sq() < 1e-12) {
                    continue;
                }
                pts.push(p);
            }
        }
        if !loop_orientation {
            pts.reverse();
        }
        dedup_closed_loop(pts)
    }

    // ------------------------------------------------------------------------
    // Assembly Graph & Solid Collection
    // ------------------------------------------------------------------------

    fn collect_shell_instances(&self) -> Vec<(u64, [[f64; 4]; 4], Option<[f32; 4]>)> {
        // Map PRODUCT_DEFINITION -> SHAPE_REPRESENTATION(s) via PRODUCT_DEFINITION_SHAPE & SHAPE_DEFINITION_REPRESENTATION
        let mut pds_to_pd: HashMap<u64, u64> = HashMap::new();
        let mut pd_to_reps: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut rep_to_rep_links: HashMap<u64, Vec<u64>> = HashMap::new();

        for (&id, e) in &self.entities {
            if e.kind == "PRODUCT_DEFINITION_SHAPE" {
                if let Some(pd_id) = e.args.get(2).and_then(|v| v.as_ref()) {
                    pds_to_pd.insert(id, pd_id);
                }
            }
        }
        for e in self.entities.values() {
            if e.kind == "SHAPE_DEFINITION_REPRESENTATION" {
                if let (Some(pds_id), Some(rep_id)) = (
                    e.args.first().and_then(|v| v.as_ref()),
                    e.args.get(1).and_then(|v| v.as_ref()),
                ) {
                    if let Some(&pd_id) = pds_to_pd.get(&pds_id) {
                        pd_to_reps.entry(pd_id).or_default().push(rep_id);
                    }
                }
            } else if e.kind == "SHAPE_REPRESENTATION_RELATIONSHIP" && e.parts.is_empty() {
                if let (Some(r1), Some(r2)) = (
                    e.args.get(2).and_then(|v| v.as_ref()),
                    e.args.get(3).and_then(|v| v.as_ref()),
                ) {
                    rep_to_rep_links.entry(r1).or_default().push(r2);
                    rep_to_rep_links.entry(r2).or_default().push(r1);
                }
            }
        }

        // Assembly links: parent_rep -> Vec<(child_rep, transform_mat4)>
        // Use NEXT_ASSEMBLY_USAGE_OCCURRENCE (relating=parent, related=child) when available
        // so both SolidWorks (rep1=child, rep2=parent) and FreeCAD/OCCT (rep1=parent, rep2=child)
        // resolve parent/child direction & rigid transform with 100% accuracy!
        let mut nauo_parent_child: HashMap<u64, (u64, u64)> = HashMap::new();
        for (&id, e) in &self.entities {
            if e.kind == "NEXT_ASSEMBLY_USAGE_OCCURRENCE" {
                if let (Some(parent_pd), Some(child_pd)) = (
                    e.args.get(3).and_then(|v| v.as_ref()),
                    e.args.get(4).and_then(|v| v.as_ref()),
                ) {
                    nauo_parent_child.insert(id, (parent_pd, child_pd));
                }
            }
        }
        let rep_belongs_to_pd = |rep_id: u64, pd_id: u64| -> bool {
            let Some(reps) = pd_to_reps.get(&pd_id) else { return false };
            if reps.contains(&rep_id) {
                return true;
            }
            if let Some(links) = rep_to_rep_links.get(&rep_id) {
                return links.iter().any(|l| reps.contains(l));
            }
            false
        };

        let mut asm_edges: HashMap<u64, Vec<(u64, [[f64; 4]; 4])>> = HashMap::new();
        let mut child_reps: HashSet<u64> = HashSet::new();
        for e in self.entities.values() {
            if e.kind == "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION" {
                let Some(rel_id) = e.args.first().and_then(|v| v.as_ref()) else { continue };
                let Some(rel) = self.get(rel_id) else { continue };
                let pds_id = e.args.get(1).and_then(|v| v.as_ref());
                // Look for REPRESENTATION_RELATIONSHIP + REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION
                let (rep1, rep2, xform_id) = if let (Some(rr), Some(rrt)) = (
                    rel.part_args("REPRESENTATION_RELATIONSHIP"),
                    rel.part_args("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"),
                ) {
                    (
                        rr.get(2).and_then(|v| v.as_ref()),
                        rr.get(3).and_then(|v| v.as_ref()),
                        rrt.first().and_then(|v| v.as_ref()),
                    )
                } else {
                    (
                        rel.args.get(2).and_then(|v| v.as_ref()),
                        rel.args.get(3).and_then(|v| v.as_ref()),
                        rel.args.get(4).and_then(|v| v.as_ref()),
                    )
                };
                let (Some(r1), Some(r2)) = (rep1, rep2) else { continue };

                // Determine whether rep1=parent & rep2=child (OCCT/FreeCAD) vs rep1=child & rep2=parent (SolidWorks)
                let mut r1_is_parent = false;
                if let Some(pds) = pds_id {
                    if let Some(&nauo_id) = pds_to_pd.get(&pds) {
                        if let Some(&(parent_pd, child_pd)) = nauo_parent_child.get(&nauo_id) {
                            if rep_belongs_to_pd(r1, parent_pd) && rep_belongs_to_pd(r2, child_pd) {
                                r1_is_parent = true;
                            }
                        }
                    }
                }
                let (parent_r, child_r, xform) = if r1_is_parent {
                    // rep1 = parent, rep2 = child -> ITEM_DEFINED_TRANSFORMATION maps child_ax (arg 3) -> parent_ax (arg 2)
                    let m = xform_id
                        .and_then(|tid| self.item_defined_transform_dir(tid, true))
                        .unwrap_or_else(mat4_identity);
                    (r1, r2, m)
                } else {
                    let m = xform_id
                        .and_then(|tid| self.item_defined_transform_dir(tid, false))
                        .unwrap_or_else(mat4_identity);
                    (r2, r1, m)
                };
                asm_edges.entry(parent_r).or_default().push((child_r, xform));
                child_reps.insert(child_r);
            }
        }

        let mut results: Vec<(u64, [[f64; 4]; 4], Option<[f32; 4]>)> = Vec::new();
        if !asm_edges.is_empty() {
            // Find root representations (appear as parent in asm_edges, never as child)
            let roots: Vec<u64> = asm_edges
                .keys()
                .copied()
                .filter(|r| !child_reps.contains(r))
                .collect();
            let mut visited_stack = HashSet::new();
            for root in roots {
                self.walk_representation(
                    root,
                    mat4_identity(),
                    &asm_edges,
                    &rep_to_rep_links,
                    &mut visited_stack,
                    &mut results,
                    0,
                );
            }
        }

        // Fallback: no assembly edges or assembly walk yielded nothing -> collect every solid/shell once at identity
        if results.is_empty() {
            let mut seen_shells = HashSet::new();
            for (&id, e) in &self.entities {
                match e.kind.as_str() {
                    "MANIFOLD_SOLID_BREP" | "FACETED_BREP" => {
                        let col = self.item_colors.get(&id).copied();
                        if let Some(sh) = e.args.get(1).and_then(|v| v.as_ref()) {
                            if seen_shells.insert(sh) {
                                results.push((sh, mat4_identity(), col.or_else(|| self.item_colors.get(&sh).copied())));
                            }
                        }
                    }
                    "BREP_WITH_VOIDS" => {
                        let col = self.item_colors.get(&id).copied();
                        if let Some(sh) = e.args.get(1).and_then(|v| v.as_ref()) {
                            if seen_shells.insert(sh) {
                                results.push((sh, mat4_identity(), col.or_else(|| self.item_colors.get(&sh).copied())));
                            }
                        }
                        if let Some(voids) = e.args.get(2) {
                            for vsh in voids.as_ref_list() {
                                if seen_shells.insert(vsh) {
                                    results.push((vsh, mat4_identity(), col.or_else(|| self.item_colors.get(&vsh).copied())));
                                }
                            }
                        }
                    }
                    "SHELL_BASED_SURFACE_MODEL" => {
                        let col = self.item_colors.get(&id).copied();
                        if let Some(shs) = e.args.get(1) {
                            for sh in shs.as_ref_list() {
                                if seen_shells.insert(sh) {
                                    results.push((sh, mat4_identity(), col.or_else(|| self.item_colors.get(&sh).copied())));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if results.is_empty() {
                for (&id, e) in &self.entities {
                    if (e.kind == "CLOSED_SHELL" || e.kind == "OPEN_SHELL") && seen_shells.insert(id) {
                        results.push((id, mat4_identity(), self.item_colors.get(&id).copied()));
                    }
                }
            }
        }
        results
    }

    fn item_defined_transform_dir(&self, id: u64, invert_order: bool) -> Option<[[f64; 4]; 4]> {
        let e = self.get(id)?;
        let args = e.part_args("ITEM_DEFINED_TRANSFORMATION")?;
        let ax1 = args.get(2).and_then(|v| v.as_ref()).and_then(|r| self.axis2_placement(r))?;
        let ax2 = args.get(3).and_then(|v| v.as_ref()).and_then(|r| self.axis2_placement(r))?;
        if invert_order {
            // ax1 = parent placement, ax2 = child origin -> maps child into parent
            Some(mat4_mul(&ax1.to_mat4(), &ax2.inverse_mat4()))
        } else {
            // SolidWorks default: ax1 = child origin, ax2 = parent placement
            Some(mat4_mul(&ax2.to_mat4(), &ax1.inverse_mat4()))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_representation(
        &self,
        rep_id: u64,
        xform: [[f64; 4]; 4],
        asm_edges: &HashMap<u64, Vec<(u64, [[f64; 4]; 4])>>,
        rep_links: &HashMap<u64, Vec<u64>>,
        visiting: &mut HashSet<u64>,
        out: &mut Vec<(u64, [[f64; 4]; 4], Option<[f32; 4]>)>,
        depth: usize,
    ) {
        if depth > 24 || !visiting.insert(rep_id) {
            return;
        }
        if let Some(rep) = self.get(rep_id) {
            let items = rep.args.get(1).map(|v| v.as_ref_list()).unwrap_or_default();
            for item_id in items {
                let Some(ie) = self.get(item_id) else { continue };
                match ie.kind.as_str() {
                    "MANIFOLD_SOLID_BREP" | "FACETED_BREP" => {
                        let col = self.item_colors.get(&item_id).copied();
                        if let Some(sh) = ie.args.get(1).and_then(|v| v.as_ref()) {
                            out.push((sh, xform, col.or_else(|| self.item_colors.get(&sh).copied())));
                        }
                    }
                    "BREP_WITH_VOIDS" => {
                        let col = self.item_colors.get(&item_id).copied();
                        if let Some(sh) = ie.args.get(1).and_then(|v| v.as_ref()) {
                            out.push((sh, xform, col.or_else(|| self.item_colors.get(&sh).copied())));
                        }
                        if let Some(voids) = ie.args.get(2) {
                            for vsh in voids.as_ref_list() {
                                out.push((vsh, xform, col.or_else(|| self.item_colors.get(&vsh).copied())));
                            }
                        }
                    }
                    "SHELL_BASED_SURFACE_MODEL" => {
                        let col = self.item_colors.get(&item_id).copied();
                        if let Some(shs) = ie.args.get(1) {
                            for sh in shs.as_ref_list() {
                                out.push((sh, xform, col.or_else(|| self.item_colors.get(&sh).copied())));
                            }
                        }
                    }
                    "MAPPED_ITEM" => {
                        if let (Some(map_id), Some(tgt_id)) = (
                            ie.args.get(1).and_then(|v| v.as_ref()),
                            ie.args.get(2).and_then(|v| v.as_ref()),
                        ) {
                            if let Some(rmap) = self.get(map_id) {
                                let src_ax = rmap
                                    .args
                                    .first()
                                    .and_then(|v| v.as_ref())
                                    .and_then(|r| self.axis2_placement(r))
                                    .unwrap_or_else(Frame3::identity);
                                let tgt_ax = self.axis2_placement(tgt_id).unwrap_or_else(Frame3::identity);
                                let m = mat4_mul(&tgt_ax.to_mat4(), &src_ax.inverse_mat4());
                                if let Some(mapped_rep) = rmap.args.get(1).and_then(|v| v.as_ref()) {
                                    self.walk_representation(
                                        mapped_rep,
                                        mat4_mul(&xform, &m),
                                        asm_edges,
                                        rep_links,
                                        visiting,
                                        out,
                                        depth + 1,
                                    );
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Follow SHAPE_REPRESENTATION_RELATIONSHIP to linked ADVANCED_BREP_SHAPE_REPRESENTATION
        if let Some(linked) = rep_links.get(&rep_id) {
            for &other in linked {
                if let Some(oe) = self.get(other) {
                    if oe.kind.contains("BREP") || oe.kind.contains("SURFACE") || oe.kind.contains("FACETED") {
                        self.walk_representation(other, xform, asm_edges, rep_links, visiting, out, depth + 1);
                    }
                }
            }
        }
        // Recurse into child assembly occurrences
        if let Some(children) = asm_edges.get(&rep_id) {
            for &(child_r, child_m) in children {
                self.walk_representation(
                    child_r,
                    mat4_mul(&xform, &child_m),
                    asm_edges,
                    rep_links,
                    visiting,
                    out,
                    depth + 1,
                );
            }
        }
        visiting.remove(&rep_id);
    }

    // ------------------------------------------------------------------------
    // Face Tessellation
    // ------------------------------------------------------------------------

    fn tessellate_face(&self, face_id: u64, xform: &[[f64; 4]; 4]) -> Vec<[Vec3; 3]> {
        let Some(fe) = self.get(face_id) else {
            return Vec::new();
        };
        if fe.kind != "ADVANCED_FACE" && fe.kind != "FACE_SURFACE" {
            return Vec::new();
        }
        let bound_ids = fe.args.get(1).map(|v| v.as_ref_list()).unwrap_or_default();
        let surf_id = fe.args.get(2).and_then(|v| v.as_ref());
        let same_sense = fe.args.get(3).and_then(|v| v.as_bool()).unwrap_or(true);

        let mut outer_loops: Vec<Vec<Vec3>> = Vec::new();
        let mut inner_loops: Vec<Vec<Vec3>> = Vec::new();
        let mut pole_verts: Vec<Vec3> = Vec::new();
        for bid in bound_ids {
            let Some(be) = self.get(bid) else { continue };
            let Some(loop_id) = be.args.get(1).and_then(|v| v.as_ref()) else { continue };
            if let Some(le) = self.get(loop_id) {
                if le.kind == "VERTEX_LOOP" {
                    if let Some(vp) = le.args.get(1).and_then(|v| v.as_ref()).and_then(|r| self.vertex_point(r)) {
                        pole_verts.push(vp);
                    }
                    continue;
                }
            }
            let orient = be.args.get(2).and_then(|v| v.as_bool()).unwrap_or(true);
            let pts = self.extract_loop_points(loop_id, orient);
            if pts.len() < 3 {
                continue;
            }
            if be.kind == "FACE_OUTER_BOUND" {
                outer_loops.push(pts);
            } else {
                inner_loops.push(pts);
            }
        }

        if outer_loops.is_empty() && inner_loops.is_empty() {
            return Vec::new();
        }

        let mut all_loops = outer_loops;
        let has_explicit_outer = !all_loops.is_empty();
        all_loops.extend(inner_loops);

        let local_tris = if let Some(sid) = surf_id.and_then(|id| self.get(id)) {
            match sid.kind.as_str() {
                "PLANE" => {
                    let frame = sid
                        .args
                        .get(1)
                        .and_then(|v| v.as_ref())
                        .and_then(|r| self.axis2_placement(r))
                        .unwrap_or_else(|| frame_from_loop(&all_loops[0]));
                    tessellate_planar_loops(&all_loops, &frame, same_sense, has_explicit_outer)
                }
                "CYLINDRICAL_SURFACE" => {
                    if let (Some(frame), Some(radius)) = (
                        sid.args.get(1).and_then(|v| v.as_ref()).and_then(|r| self.axis2_placement(r)),
                        sid.args.get(2).and_then(|v| v.as_f64()),
                    ) {
                        tessellate_cylindrical_face(&all_loops, &frame, radius, same_sense)
                    } else {
                        tessellate_fallback_loops(&all_loops, same_sense)
                    }
                }
                "CONICAL_SURFACE" => {
                    if let (Some(frame), Some(radius), Some(semi_angle)) = (
                        sid.args.get(1).and_then(|v| v.as_ref()).and_then(|r| self.axis2_placement(r)),
                        sid.args.get(2).and_then(|v| v.as_f64()),
                        sid.args.get(3).and_then(|v| v.as_f64()),
                    ) {
                        tessellate_conical_face(&all_loops, &pole_verts, &frame, radius, semi_angle, same_sense)
                    } else {
                        tessellate_fallback_loops(&all_loops, same_sense)
                    }
                }
                "SPHERICAL_SURFACE" => {
                    if let (Some(frame), Some(radius)) = (
                        sid.args.get(1).and_then(|v| v.as_ref()).and_then(|r| self.axis2_placement(r)),
                        sid.args.get(2).and_then(|v| v.as_f64()),
                    ) {
                        tessellate_spherical_face(&all_loops, &pole_verts, &frame, radius, same_sense)
                    } else {
                        tessellate_fallback_loops(&all_loops, same_sense)
                    }
                }
                "TOROIDAL_SURFACE" => {
                    if let (Some(frame), Some(major_r), Some(minor_r)) = (
                        sid.args.get(1).and_then(|v| v.as_ref()).and_then(|r| self.axis2_placement(r)),
                        sid.args.get(2).and_then(|v| v.as_f64()),
                        sid.args.get(3).and_then(|v| v.as_f64()),
                    ) {
                        tessellate_toroidal_face(&all_loops, &frame, major_r, minor_r, same_sense)
                    } else {
                        tessellate_fallback_loops(&all_loops, same_sense)
                    }
                }
                _ if sid.has_type("B_SPLINE_SURFACE")
                    || sid.has_type("B_SPLINE_SURFACE_WITH_KNOTS")
                    || sid.has_type("BEZIER_SURFACE")
                    || sid.has_type("QUASI_UNIFORM_SURFACE")
                    || sid.has_type("UNIFORM_SURFACE") =>
                {
                    self.tessellate_nurbs_surface(surf_id.unwrap(), &all_loops, same_sense)
                        .unwrap_or_else(|| tessellate_fallback_loops(&all_loops, same_sense))
                }
                "SURFACE_OF_LINEAR_EXTRUSION" => {
                    self.tessellate_extrusion_surface(sid, &all_loops, same_sense)
                        .unwrap_or_else(|| tessellate_fallback_loops(&all_loops, same_sense))
                }
                "SURFACE_OF_REVOLUTION" => {
                    self.tessellate_revolution_surface(sid, &all_loops, same_sense)
                        .unwrap_or_else(|| tessellate_fallback_loops(&all_loops, same_sense))
                }
                _ => tessellate_fallback_loops(&all_loops, same_sense),
            }
        } else {
            tessellate_fallback_loops(&all_loops, same_sense)
        };

        let det = mat4_det3(xform);
        local_tris
            .into_iter()
            .map(|[a, b, c]| {
                let ta = mat4_pt(xform, a);
                let tb = mat4_pt(xform, b);
                let tc = mat4_pt(xform, c);
                if det < 0.0 {
                    [ta, tc, tb]
                } else {
                    [ta, tb, tc]
                }
            })
            .collect()
    }

    fn tessellate_extrusion_surface(
        &self,
        sid: &StepEntity,
        loops: &[Vec<Vec3>],
        same_sense: bool,
    ) -> Option<Vec<[Vec3; 3]>> {
        let curve_id = sid.args.get(1).and_then(|v| v.as_ref())?;
        let dir = sid.args.get(2).and_then(|v| v.as_ref()).and_then(|r| self.vector(r))?;
        if dir.len_sq() < 1e-20 || loops.is_empty() {
            return None;
        }
        let d_hat = dir.normalized();
        let prof = self.sample_nurbs_curve(curve_id)?;
        if prof.len() < 2 {
            return None;
        }
        // Compute extrusion extent along d_hat observed across boundary loops relative to profile
        let base_z = prof[0].dot(d_hat);
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for lp in loops {
            for &p in lp {
                let v = p.dot(d_hat) - base_z;
                v_min = v_min.min(v);
                v_max = v_max.max(v);
            }
        }
        if !(v_max > v_min + 1e-9) {
            return None;
        }
        let mut tris = Vec::with_capacity((prof.len() - 1) * 2);
        for i in 0..(prof.len() - 1) {
            let a = prof[i];
            let b = prof[i + 1];
            let p00 = a + d_hat * v_min;
            let p10 = b + d_hat * v_min;
            let p11 = b + d_hat * v_max;
            let p01 = a + d_hat * v_max;
            push_quad_tris(&mut tris, p00, p10, p11, p01, !same_sense);
        }
        if tris.is_empty() { None } else { Some(tris) }
    }

    fn tessellate_revolution_surface(
        &self,
        sid: &StepEntity,
        loops: &[Vec<Vec3>],
        same_sense: bool,
    ) -> Option<Vec<[Vec3; 3]>> {
        let (origin, axis) = sid
            .args
            .get(2)
            .and_then(|v| v.as_ref())
            .and_then(|r| self.axis1_placement(r))?;
        let (x, y, z) = ortho_basis_from_z(axis, None);
        let frame = Frame3 { origin, x, y, z };
        let curve_id = sid.args.get(1).and_then(|v| v.as_ref())?;
        let prof_pts = self.sample_nurbs_curve(curve_id)?;
        if prof_pts.len() < 2 {
            return None;
        }
        // Revolve profile around axis over angular span observed in loops
        let mut thetas = Vec::new();
        for lp in loops {
            for &p in lp {
                let loc = frame.to_local(p);
                if (loc.x * loc.x + loc.y * loc.y) > 1e-10 {
                    thetas.push(loc.y.atan2(loc.x));
                }
            }
        }
        if thetas.is_empty() {
            return None;
        }
        // Full 360 revolution check vs partial arc
        let (th0, dth) = angular_span_from_loops(loops, &frame);
        let n_ang = ((dth.abs() / TAU) * CIRCLE_SEGS_FULL as f64).ceil().clamp(4.0, CIRCLE_SEGS_FULL as f64) as usize;
        let prof_rz: Vec<(f64, f64)> = prof_pts
            .iter()
            .map(|&p| {
                let l = frame.to_local(p);
                ((l.x * l.x + l.y * l.y).sqrt(), l.z)
            })
            .collect();
        let mut tris = Vec::new();
        for i in 0..n_ang {
            let a0 = th0 + dth * (i as f64 / n_ang as f64);
            let a1 = th0 + dth * ((i + 1) as f64 / n_ang as f64);
            for j in 0..(prof_rz.len() - 1) {
                let (r0, z0) = prof_rz[j];
                let (r1, z1) = prof_rz[j + 1];
                let p00 = frame.to_world(r0 * a0.cos(), r0 * a0.sin(), z0);
                let p10 = frame.to_world(r0 * a1.cos(), r0 * a1.sin(), z0);
                let p11 = frame.to_world(r1 * a1.cos(), r1 * a1.sin(), z1);
                let p01 = frame.to_world(r1 * a0.cos(), r1 * a0.sin(), z1);
                push_quad_tris(&mut tris, p00, p10, p11, p01, !same_sense);
            }
        }
        if tris.is_empty() { None } else { Some(tris) }
    }

    fn tessellate_nurbs_surface(
        &self,
        surf_id: u64,
        loops: &[Vec<Vec3>],
        same_sense: bool,
    ) -> Option<Vec<[Vec3; 3]>> {
        let e = self.get(surf_id)?;
        let (deg_u, deg_v, ctrl_grid_refs, u_mults, v_mults, u_knots, v_knots) = if e.parts.is_empty() {
            let args = e
                .part_args("B_SPLINE_SURFACE_WITH_KNOTS")
                .or_else(|| e.part_args("B_SPLINE_SURFACE"))
                .or_else(|| e.part_args("BEZIER_SURFACE"))
                .or_else(|| e.part_args("QUASI_UNIFORM_SURFACE"))
                .or_else(|| e.part_args("UNIFORM_SURFACE"))?;
            let du = args.get(1)?.as_i64()? as usize;
            let dv = args.get(2)?.as_i64()? as usize;
            let rows = args.get(3)?.as_list()?;
            let grid: Vec<Vec<u64>> = rows.iter().map(|r| r.as_ref_list()).collect();
            let um = args.get(8).and_then(|v| v.as_list()).map(|l| {
                l.iter().filter_map(|x| x.as_i64().map(|n| n.max(1) as usize)).collect::<Vec<_>>()
            });
            let vm = args.get(9).and_then(|v| v.as_list()).map(|l| {
                l.iter().filter_map(|x| x.as_i64().map(|n| n.max(1) as usize)).collect::<Vec<_>>()
            });
            let uk = args.get(10).and_then(|v| v.as_list()).map(|l| {
                l.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>()
            });
            let vk = args.get(11).and_then(|v| v.as_list()).map(|l| {
                l.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>()
            });
            (du, dv, grid, um, vm, uk, vk)
        } else {
            let bs = e.part_args("B_SPLINE_SURFACE")?;
            let du = bs.first()?.as_i64()? as usize;
            let dv = bs.get(1)?.as_i64()? as usize;
            let rows = bs.get(2)?.as_list()?;
            let grid: Vec<Vec<u64>> = rows.iter().map(|r| r.as_ref_list()).collect();
            let (um, vm, uk, vk) = if let Some(bk) = e.part_args("B_SPLINE_SURFACE_WITH_KNOTS") {
                let um = bk.first().and_then(|v| v.as_list()).map(|l| {
                    l.iter().filter_map(|x| x.as_i64().map(|n| n.max(1) as usize)).collect::<Vec<_>>()
                });
                let vm = bk.get(1).and_then(|v| v.as_list()).map(|l| {
                    l.iter().filter_map(|x| x.as_i64().map(|n| n.max(1) as usize)).collect::<Vec<_>>()
                });
                let uk = bk.get(2).and_then(|v| v.as_list()).map(|l| {
                    l.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>()
                });
                let vk = bk.get(3).and_then(|v| v.as_list()).map(|l| {
                    l.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>()
                });
                (um, vm, uk, vk)
            } else {
                (None, None, None, None)
            };
            (du, dv, grid, um, vm, uk, vk)
        };

        let nu_ctrl = ctrl_grid_refs.len();
        if nu_ctrl < 2 {
            return None;
        }
        let nv_ctrl = ctrl_grid_refs[0].len();
        if nv_ctrl < 2 {
            return None;
        }
        let mut ctrl_pts: Vec<Vec<Vec3>> = Vec::with_capacity(nu_ctrl);
        for row in &ctrl_grid_refs {
            let pts: Vec<Vec3> = row.iter().filter_map(|&id| self.cartesian_point(id)).collect();
            if pts.len() != nv_ctrl {
                return None;
            }
            ctrl_pts.push(pts);
        }

        let mut weights = vec![vec![1.0_f64; nv_ctrl]; nu_ctrl];
        if let Some(rw) = e.part_args("RATIONAL_B_SPLINE_SURFACE") {
            let w_rows = if e.parts.is_empty() {
                rw.last().and_then(|v| v.as_list())
            } else {
                rw.first().and_then(|v| v.as_list())
            };
            if let Some(rows) = w_rows {
                if rows.len() == nu_ctrl {
                    for (i, r) in rows.iter().enumerate() {
                        if let Some(cols) = r.as_list() {
                            if cols.len() == nv_ctrl {
                                for (j, val) in cols.iter().enumerate() {
                                    if let Some(w) = val.as_f64() {
                                        weights[i][j] = w;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let du = deg_u.min(nu_ctrl - 1).max(1);
        let dv = deg_v.min(nv_ctrl - 1).max(1);
        let ku = expand_knots(nu_ctrl, du, u_mults.as_deref(), u_knots.as_deref());
        let kv = expand_knots(nv_ctrl, dv, v_mults.as_deref(), v_knots.as_deref());
        let u0 = ku[du];
        let u1 = ku[nu_ctrl];
        let v0 = kv[dv];
        let v1 = kv[nv_ctrl];
        if !(u1 > u0 && v1 > v0) {
            return None;
        }

        let grid_u = (nu_ctrl * 3).clamp(6, NURBS_SURF_MAX_DIV);
        let grid_v = (nv_ctrl * 3).clamp(6, NURBS_SURF_MAX_DIV);
        let mut grid_pts = vec![vec![Vec3::ZERO; grid_v + 1]; grid_u + 1];
        for i in 0..=grid_u {
            let u = u0 + (u1 - u0) * (i as f64 / grid_u as f64);
            for j in 0..=grid_v {
                let v = v0 + (v1 - v0) * (j as f64 / grid_v as f64);
                grid_pts[i][j] = eval_nurbs_surface(&ctrl_pts, &weights, du, dv, &ku, &kv, u, v);
            }
        }

        // Project boundary loops to nearest UV coordinates on the evaluated grid
        let mut uv_loops: Vec<Vec<[f64; 2]>> = Vec::with_capacity(loops.len());
        for lp in loops {
            let mut uvl = Vec::with_capacity(lp.len());
            for &pt in lp {
                let mut best_d = f64::INFINITY;
                let mut bi = 0usize;
                let mut bj = 0usize;
                for i in 0..=grid_u {
                    for j in 0..=grid_v {
                        let d = (grid_pts[i][j] - pt).len_sq();
                        if d < best_d {
                            best_d = d;
                            bi = i;
                            bj = j;
                        }
                    }
                }
                let u_val = u0 + (u1 - u0) * (bi as f64 / grid_u as f64);
                let v_val = v0 + (v1 - v0) * (bj as f64 / grid_v as f64);
                uvl.push([u_val, v_val]);
            }
            uv_loops.push(uvl);
        }

        // Check if face covers the whole UV patch without internal holes -> emit clean regular NURBS grid!
        let (mut u_lo, mut u_hi, mut v_lo, mut v_hi) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for lp in &uv_loops {
            for &[u, v] in lp {
                u_lo = u_lo.min(u);
                u_hi = u_hi.max(u);
                v_lo = v_lo.min(v);
                v_hi = v_hi.max(v);
            }
        }
        let du_span = (u_hi - u_lo) / (u1 - u0);
        let dv_span = (v_hi - v_lo) / (v1 - v0);
        if loops.len() == 1 && du_span > 0.85 && dv_span > 0.85 {
            let mut tris = Vec::with_capacity(grid_u * grid_v * 2);
            for i in 0..grid_u {
                for j in 0..grid_v {
                    push_quad_tris(
                        &mut tris,
                        grid_pts[i][j],
                        grid_pts[i + 1][j],
                        grid_pts[i + 1][j + 1],
                        grid_pts[i][j + 1],
                        !same_sense,
                    );
                }
            }
            return Some(tris);
        }

        // Trimmed NURBS patch: keep quads whose centers lie inside outer loop & outside inner holes
        let uv_loops_clean: Vec<Vec<[f64; 2]>> = uv_loops.into_iter().filter(|l| l.len() >= 3).collect();
        if uv_loops_clean.is_empty() {
            return None;
        }
        let mut tris = Vec::new();
        for i in 0..grid_u {
            let um = u0 + (u1 - u0) * ((i as f64 + 0.5) / grid_u as f64);
            for j in 0..grid_v {
                let vm = v0 + (v1 - v0) * ((j as f64 + 0.5) / grid_v as f64);
                let in_outer = point_in_poly_2d([um, vm], &uv_loops_clean[0]);
                let in_hole = uv_loops_clean[1..].iter().any(|h| point_in_poly_2d([um, vm], h));
                if in_outer && !in_hole {
                    push_quad_tris(
                        &mut tris,
                        grid_pts[i][j],
                        grid_pts[i + 1][j],
                        grid_pts[i + 1][j + 1],
                        grid_pts[i][j + 1],
                        !same_sense,
                    );
                }
            }
        }
        if tris.is_empty() {
            None
        } else {
            Some(tris)
        }
    }
}

// ============================================================================
// 4. Cox-de Boor NURBS Math
// ============================================================================

fn expand_knots(n_ctrl: usize, degree: usize, mults: Option<&[usize]>, knots: Option<&[f64]>) -> Vec<f64> {
    let expected = n_ctrl + degree + 1;
    if let (Some(ms), Some(ks)) = (mults, knots) {
        if ms.len() == ks.len() && !ms.is_empty() {
            let mut out = Vec::with_capacity(expected);
            for (&m, &k) in ms.iter().zip(ks.iter()) {
                for _ in 0..m {
                    out.push(k);
                }
            }
            if out.len() >= expected {
                out.truncate(expected);
                return out;
            }
        }
    }
    // Clamped uniform fallback knot vector
    let mut out = Vec::with_capacity(expected);
    for i in 0..expected {
        if i <= degree {
            out.push(0.0);
        } else if i >= n_ctrl {
            out.push(1.0);
        } else {
            out.push((i - degree) as f64 / (n_ctrl - degree) as f64);
        }
    }
    out
}

fn find_knot_span(n_ctrl: usize, degree: usize, knots: &[f64], u: f64) -> usize {
    if u >= knots[n_ctrl] {
        return n_ctrl - 1;
    }
    if u <= knots[degree] {
        return degree;
    }
    let mut lo = degree;
    let mut hi = n_ctrl;
    let mut mid = (lo + hi) / 2;
    while u < knots[mid] || u >= knots[mid + 1] {
        if u < knots[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
        mid = (lo + hi) / 2;
        if lo + 1 >= hi {
            break;
        }
    }
    mid
}

fn basis_funs(span: usize, u: f64, degree: usize, knots: &[f64]) -> Vec<f64> {
    let mut n = vec![0.0; degree + 1];
    let mut left = vec![0.0; degree + 1];
    let mut right = vec![0.0; degree + 1];
    n[0] = 1.0;
    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom.abs() > 1e-18 { n[r] / denom } else { 0.0 };
            n[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        n[j] = saved;
    }
    n
}

fn eval_nurbs_curve(ctrl: &[Vec3], weights: &[f64], degree: usize, knots: &[f64], t: f64) -> Vec3 {
    let span = find_knot_span(ctrl.len(), degree, knots, t);
    let bf = basis_funs(span, t, degree, knots);
    let mut sum = Vec3::ZERO;
    let mut w_sum = 0.0;
    for j in 0..=degree {
        let idx = (span + j).saturating_sub(degree).min(ctrl.len() - 1);
        let bw = bf[j] * weights[idx];
        sum = sum + ctrl[idx] * bw;
        w_sum += bw;
    }
    if w_sum.abs() > 1e-18 { sum * (1.0 / w_sum) } else { ctrl[0] }
}

fn eval_nurbs_surface(
    ctrl: &[Vec<Vec3>],
    weights: &[Vec<f64>],
    du: usize,
    dv: usize,
    ku: &[f64],
    kv: &[f64],
    u: f64,
    v: f64,
) -> Vec3 {
    let nu = ctrl.len();
    let nv = ctrl[0].len();
    let su = find_knot_span(nu, du, ku, u);
    let sv = find_knot_span(nv, dv, kv, v);
    let bu = basis_funs(su, u, du, ku);
    let bv = basis_funs(sv, v, dv, kv);
    let mut sum = Vec3::ZERO;
    let mut w_sum = 0.0;
    for i in 0..=du {
        let iu = (su + i).saturating_sub(du).min(nu - 1);
        for j in 0..=dv {
            let iv = (sv + j).saturating_sub(dv).min(nv - 1);
            let bw = bu[i] * bv[j] * weights[iu][iv];
            sum = sum + ctrl[iu][iv] * bw;
            w_sum += bw;
        }
    }
    if w_sum.abs() > 1e-18 { sum * (1.0 / w_sum) } else { ctrl[0][0] }
}

// ============================================================================
// 5. Analytic Surface Tessellators & 2D Polygon+Holes Ear-Clipper
// ============================================================================

fn dedup_closed_loop(pts: Vec<Vec3>) -> Vec<Vec3> {
    let mut out: Vec<Vec3> = Vec::with_capacity(pts.len());
    for p in pts {
        if out.last().is_some_and(|prev| (*prev - p).len_sq() < 1e-12) {
            continue;
        }
        out.push(p);
    }
    while out.len() >= 2 && (*out.first().unwrap() - *out.last().unwrap()).len_sq() < 1e-12 {
        out.pop();
    }
    out
}

fn mat4_det3(m: &[[f64; 4]; 4]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn push_quad_tris(out: &mut Vec<[Vec3; 3]>, p00: Vec3, p10: Vec3, p11: Vec3, p01: Vec3, flip: bool) {
    let mut add = |a: Vec3, b: Vec3, c: Vec3| {
        if (b - a).cross(c - a).len_sq() > 1e-22 {
            if flip {
                out.push([a, c, b]);
            } else {
                out.push([a, b, c]);
            }
        }
    };
    add(p00, p10, p11);
    add(p00, p11, p01);
}

fn frame_from_loop(pts: &[Vec3]) -> Frame3 {
    let mut nrm = Vec3::ZERO;
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        nrm.x += (a.y - b.y) * (a.z + b.z);
        nrm.y += (a.z - b.z) * (a.x + b.x);
        nrm.z += (a.x - b.x) * (a.y + b.y);
    }
    let origin = pts[0];
    let (x, y, z) = ortho_basis_from_z(nrm, None);
    Frame3 { origin, x, y, z }
}

fn signed_area_2d(poly: &[[f64; 2]]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        s += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * s
}

fn point_in_poly_2d(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        let cond = (pi[1] > pt[1]) != (pj[1] > pt[1]);
        if cond {
            let x_int = pj[0] + (pt[1] - pj[1]) * (pi[0] - pj[0]) / (pi[1] - pj[1]);
            if pt[0] < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn cross2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn pt_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = cross2d(a, b, p);
    let c2 = cross2d(b, c, p);
    let c3 = cross2d(c, a, p);
    c1 >= -1e-12 && c2 >= -1e-12 && c3 >= -1e-12
}

/// Bridge inner CW holes into outer CCW polygon using rightmost-vertex visibility cut.
fn bridge_holes_2d(mut outer: Vec<[f64; 2]>, mut holes: Vec<Vec<[f64; 2]>>) -> Vec<[f64; 2]> {
    if holes.is_empty() {
        return outer;
    }
    // Sort holes descending by maximum X vertex so bridges never cross unprocessed holes
    holes.sort_by(|a, b| {
        let ma = a.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        let mb = b.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        mb.partial_cmp(&ma).unwrap_or(std::cmp::Ordering::Equal)
    });

    for mut hole in holes {
        if hole.len() < 3 {
            continue;
        }
        if signed_area_2d(&hole) > 0.0 {
            hole.reverse();
        }
        // Rightmost vertex M of hole
        let m_idx = hole
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let m_pt = hole[m_idx];

        // Cast horizontal ray +X from M to find nearest edge intersection on `outer`
        let n = outer.len();
        let mut best_x = f64::INFINITY;
        let mut best_edge = 0usize;
        let mut found_ray = false;
        for i in 0..n {
            let a = outer[i];
            let b = outer[(i + 1) % n];
            if (a[1] <= m_pt[1] && b[1] > m_pt[1]) || (b[1] <= m_pt[1] && a[1] > m_pt[1]) {
                let t = (m_pt[1] - a[1]) / (b[1] - a[1]);
                let ix = a[0] + t * (b[0] - a[0]);
                if ix >= m_pt[0] - 1e-12 && ix < best_x {
                    best_x = ix;
                    best_edge = i;
                    found_ray = true;
                }
            }
        }
        let bridge_idx = if found_ray {
            let ea = outer[best_edge];
            let eb = outer[(best_edge + 1) % n];
            let cand_idx = if ea[0] >= eb[0] { best_edge } else { (best_edge + 1) % n };
            let i_pt = [best_x, m_pt[1]];
            let p_pt = outer[cand_idx];
            // Check if any reflex vertex of `outer` lies strictly inside triangle (M, I, P)
            let mut chosen = cand_idx;
            let mut best_angle = f64::INFINITY;
            for k in 0..n {
                if k == cand_idx {
                    continue;
                }
                let r = outer[k];
                if r[0] >= m_pt[0] - 1e-12 && pt_in_tri_2d(r, m_pt, i_pt, p_pt) {
                    let ang = (r[1] - m_pt[1]).abs().atan2((r[0] - m_pt[0]).max(1e-12));
                    if ang < best_angle {
                        best_angle = ang;
                        chosen = k;
                    }
                }
            }
            chosen
        } else {
            // Fallback: nearest vertex on outer
            outer
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (a[0] - m_pt[0]).powi(2) + (a[1] - m_pt[1]).powi(2);
                    let db = (b[0] - m_pt[0]).powi(2) + (b[1] - m_pt[1]).powi(2);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        // Splice hole into outer at bridge_idx -> hole[m_idx..] -> hole[..=m_idx] -> outer[bridge_idx]
        let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
        merged.extend_from_slice(&outer[..=bridge_idx]);
        for k in 0..=hole.len() {
            merged.push(hole[(m_idx + k) % hole.len()]);
        }
        merged.push(outer[bridge_idx]);
        if bridge_idx + 1 < outer.len() {
            merged.extend_from_slice(&outer[bridge_idx + 1..]);
        }
        outer = merged;
    }
    outer
}

/// Robust 2D ear-clipping triangulator for a CCW simple polygon (returns index triples into `poly`).
fn ear_clip_2d(poly: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let n = poly.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    let mut idxs: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = n * n + 16;

    while idxs.len() > 3 && guard > 0 {
        guard -= 1;
        let m = idxs.len();
        let mut clipped = false;
        for i in 0..m {
            let ip = idxs[(i + m - 1) % m];
            let ic = idxs[i];
            let inx = idxs[(i + 1) % m];
            let a = poly[ip];
            let b = poly[ic];
            let c = poly[inx];
            if cross2d(a, b, c) <= 1e-12 {
                continue;
            }
            let mut has_inside = false;
            for &k in &idxs {
                if k == ip || k == ic || k == inx {
                    continue;
                }
                let p = poly[k];
                // Skip coincident bridge duplicates
                if ((p[0] - a[0]).powi(2) + (p[1] - a[1]).powi(2)) < 1e-18
                    || ((p[0] - b[0]).powi(2) + (p[1] - b[1]).powi(2)) < 1e-18
                    || ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)) < 1e-18
                {
                    continue;
                }
                if pt_in_tri_2d(p, a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                tris.push([ip, ic, inx]);
                idxs.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate / collinear sliver fallback: clip vertex with largest non-negative cross product
            let mut best_i = 0;
            let mut best_c = f64::NEG_INFINITY;
            for i in 0..m {
                let c = cross2d(poly[idxs[(i + m - 1) % m]], poly[idxs[i]], poly[idxs[(i + 1) % m]]);
                if c > best_c {
                    best_c = c;
                    best_i = i;
                }
            }
            let ip = idxs[(best_i + m - 1) % m];
            let ic = idxs[best_i];
            let inx = idxs[(best_i + 1) % m];
            tris.push([ip, ic, inx]);
            idxs.remove(best_i);
        }
    }
    if idxs.len() == 3 {
        tris.push([idxs[0], idxs[1], idxs[2]]);
    }
    tris
}

fn tessellate_planar_loops(
    loops: &[Vec<Vec3>],
    frame: &Frame3,
    same_sense: bool,
    has_explicit_outer: bool,
) -> Vec<[Vec3; 3]> {
    let mut polys_2d: Vec<Vec<[f64; 2]>> = loops
        .iter()
        .map(|lp| {
            lp.iter()
                .map(|&p| {
                    let l = frame.to_local(p);
                    [l.x, l.y]
                })
                .collect()
        })
        .collect();
    if polys_2d.is_empty() {
        return Vec::new();
    }
    // If no explicit FACE_OUTER_BOUND, pick the largest-area loop as outer boundary
    let outer_idx = if has_explicit_outer {
        0
    } else {
        polys_2d
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                signed_area_2d(a)
                    .abs()
                    .partial_cmp(&signed_area_2d(b).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    };
    let mut outer = polys_2d.remove(outer_idx);
    if signed_area_2d(&outer) < 0.0 {
        outer.reverse();
    }
    let merged = bridge_holes_2d(outer, polys_2d);
    let idx_tris = ear_clip_2d(&merged);
    let mut out = Vec::with_capacity(idx_tris.len());
    for [i0, i1, i2] in idx_tris {
        let p0 = frame.to_world(merged[i0][0], merged[i0][1], 0.0);
        let p1 = frame.to_world(merged[i1][0], merged[i1][1], 0.0);
        let p2 = frame.to_world(merged[i2][0], merged[i2][1], 0.0);
        if (p1 - p0).cross(p2 - p0).len_sq() > 1e-22 {
            if same_sense {
                out.push([p0, p1, p2]);
            } else {
                out.push([p0, p2, p1]);
            }
        }
    }
    out
}

fn tessellate_fallback_loops(loops: &[Vec<Vec3>], same_sense: bool) -> Vec<[Vec3; 3]> {
    if loops.is_empty() || loops[0].len() < 3 {
        return Vec::new();
    }
    let frame = frame_from_loop(&loops[0]);
    tessellate_planar_loops(loops, &frame, same_sense, true)
}

fn unwrap_angle(prev: f64, cur: f64) -> f64 {
    let mut d = cur - prev;
    while d > PI {
        d -= TAU;
    }
    while d < -PI {
        d += TAU;
    }
    prev + d
}

fn angular_span_from_loops(loops: &[Vec<Vec3>], frame: &Frame3) -> (f64, f64) {
    let mut min_a = f64::INFINITY;
    let mut max_a = f64::NEG_INFINITY;
    for lp in loops {
        let mut prev: Option<f64> = None;
        for &p in lp {
            let l = frame.to_local(p);
            if l.x * l.x + l.y * l.y < 1e-12 {
                continue;
            }
            let raw = l.y.atan2(l.x);
            let a = match prev {
                Some(pa) => unwrap_angle(pa, raw),
                None => raw,
            };
            prev = Some(a);
            min_a = min_a.min(a);
            max_a = max_a.max(a);
        }
    }
    if !min_a.is_finite() || (max_a - min_a) >= TAU - 0.15 {
        (0.0, TAU)
    } else {
        (min_a, (max_a - min_a).max(0.05))
    }
}

/// Tessellate a `CYLINDRICAL_SURFACE`: handles both closed 360° cylinder walls (2 circular cap loops)
/// and arbitrary trimmed cylindrical patches (half-cylinders, cylinders with side cutouts/holes).
fn tessellate_cylindrical_face(
    loops: &[Vec<Vec3>],
    frame: &Frame3,
    radius: f64,
    same_sense: bool,
) -> Vec<[Vec3; 3]> {
    if radius <= 1e-12 || loops.is_empty() {
        return Vec::new();
    }
    // Check if loops include periodic full-circle cap loops (net angular winding ≈ ±2π)
    let mut periodic_loops: Vec<(f64, Vec<(f64, f64)>)> = Vec::new();
    let mut non_periodic_loops: Vec<Vec<[f64; 2]>> = Vec::new();

    for lp in loops {
        let mut prev_a: Option<f64> = None;
        let mut first_a = 0.0;
        let mut uv_pts: Vec<[f64; 2]> = Vec::with_capacity(lp.len());
        let mut z_sum = 0.0;
        for &p in lp {
            let l = frame.to_local(p);
            let raw = l.y.atan2(l.x);
            let a = match prev_a {
                Some(pa) => unwrap_angle(pa, raw),
                None => {
                    first_a = raw;
                    raw
                }
            };
            prev_a = Some(a);
            z_sum += l.z;
            uv_pts.push([a, l.z]);
        }
        if uv_pts.len() < 3 {
            continue;
        }
        let last_a = uv_pts.last().unwrap()[0];
        let closing_a = unwrap_angle(last_a, first_a);
        let winding = (closing_a - first_a).abs();
        if winding > PI * 1.5 {
            // Periodic loop wrapping 360° around cylinder axis!
            let pairs: Vec<(f64, f64)> = uv_pts.iter().map(|&[a, z]| (a.rem_euclid(TAU), z)).collect();
            periodic_loops.push((z_sum / uv_pts.len() as f64, pairs));
        } else {
            non_periodic_loops.push(uv_pts);
        }
    }

    // Case A: Closed 360° cylindrical sleeve bounded by 2 periodic end loops (most common SolidWorks cylinder!)
    if periodic_loops.len() == 2 && non_periodic_loops.is_empty() {
        periodic_loops.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut bot = periodic_loops[0].1.clone();
        let mut top = periodic_loops[1].1.clone();
        bot.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        top.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let eval_z = |ring: &[(f64, f64)], th: f64| -> f64 {
            let m = ring.len();
            if m == 1 {
                return ring[0].1;
            }
            let pos = ring.partition_point(|&(a, _)| a < th);
            let (a0, z0) = if pos == 0 {
                (ring[m - 1].0 - TAU, ring[m - 1].1)
            } else {
                ring[pos - 1]
            };
            let (a1, z1) = if pos == m {
                (ring[0].0 + TAU, ring[0].1)
            } else {
                ring[pos]
            };
            let span = a1 - a0;
            if span.abs() < 1e-12 {
                z0
            } else {
                let t = ((th - a0) / span).clamp(0.0, 1.0);
                z0 + (z1 - z0) * t
            }
        };
        let n = CIRCLE_SEGS_FULL;
        let mut tris = Vec::with_capacity(n * 2);
        for i in 0..n {
            let a0 = TAU * (i as f64 / n as f64);
            let a1 = TAU * ((i + 1) as f64 / n as f64);
            let z00 = eval_z(&bot, a0);
            let z10 = eval_z(&bot, a1);
            let z11 = eval_z(&top, a1);
            let z01 = eval_z(&top, a0);
            let p00 = frame.to_world(radius * a0.cos(), radius * a0.sin(), z00);
            let p10 = frame.to_world(radius * a1.cos(), radius * a1.sin(), z10);
            let p11 = frame.to_world(radius * a1.cos(), radius * a1.sin(), z11);
            let p01 = frame.to_world(radius * a0.cos(), radius * a0.sin(), z01);
            // Outward normal of cylinder at (a, z) is +radial = (dP/da) x (dP/dz), which matches (p00,p10,p11)
            push_quad_tris(&mut tris, p00, p10, p11, p01, !same_sense);
        }
        return tris;
    }

    // Case B: Periodic cylinder WITH side holes (e.g. string post with through-hole!) -> unwrap to [0, 2π] grid
    if periodic_loops.len() >= 2 && !non_periodic_loops.is_empty() {
        periodic_loops.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let z_min = periodic_loops.first().unwrap().0;
        let z_max = periodic_loops.last().unwrap().0;
        let nu = CIRCLE_SEGS_FULL;
        let nv = 12usize;
        let hole_polys: Vec<Vec<[f64; 2]>> = non_periodic_loops
            .iter()
            .map(|h| {
                // Shift hole into [0, 2π] around its mean theta
                let mean_a = h.iter().map(|p| p[0]).sum::<f64>() / h.len() as f64;
                let shift = mean_a.rem_euclid(TAU) - mean_a;
                h.iter().map(|&[a, z]| [a + shift, z]).collect()
            })
            .collect();
        let mut tris = Vec::with_capacity(nu * nv * 2);
        for i in 0..nu {
            let a0 = TAU * (i as f64 / nu as f64);
            let a1 = TAU * ((i + 1) as f64 / nu as f64);
            let am = 0.5 * (a0 + a1);
            for j in 0..nv {
                let z0 = z_min + (z_max - z_min) * (j as f64 / nv as f64);
                let z1 = z_min + (z_max - z_min) * ((j + 1) as f64 / nv as f64);
                let zm = 0.5 * (z0 + z1);
                let in_hole = hole_polys.iter().any(|hp| {
                    point_in_poly_2d([am, zm], hp)
                        || point_in_poly_2d([am + TAU, zm], hp)
                        || point_in_poly_2d([am - TAU, zm], hp)
                });
                if in_hole {
                    continue;
                }
                let p00 = frame.to_world(radius * a0.cos(), radius * a0.sin(), z0);
                let p10 = frame.to_world(radius * a1.cos(), radius * a1.sin(), z0);
                let p11 = frame.to_world(radius * a1.cos(), radius * a1.sin(), z1);
                let p01 = frame.to_world(radius * a0.cos(), radius * a0.sin(), z1);
                push_quad_tris(&mut tris, p00, p10, p11, p01, !same_sense);
            }
        }
        return tris;
    }

    // Case C: Trimmed cylinder patch (half-cylinder, arc fillet, partial boss) in UV (theta, z)
    if non_periodic_loops.is_empty() {
        return tessellate_fallback_loops(loops, same_sense);
    }
    tessellate_uv_trimmed_surface(
        non_periodic_loops,
        TAU / CIRCLE_SEGS_FULL as f64,
        None,
        true,
        false,
        &|a, z| frame.to_world(radius * a.cos(), radius * a.sin(), z),
        same_sense,
    )
}

fn tessellate_conical_face(
    loops: &[Vec<Vec3>],
    pole_verts: &[Vec3],
    frame: &Frame3,
    radius: f64,
    semi_angle: f64,
    same_sense: bool,
) -> Vec<[Vec3; 3]> {
    let tan_a = semi_angle.tan();
    let eval_cone = |a: f64, z: f64| -> Vec3 {
        let r = (radius + z * tan_a).max(0.0);
        frame.to_world(r * a.cos(), r * a.sin(), z)
    };
    let mut periodic_z: Vec<f64> = Vec::new();
    let mut uv_loops: Vec<Vec<[f64; 2]>> = Vec::new();
    for lp in loops {
        let mut prev_a: Option<f64> = None;
        let mut first_a = 0.0;
        let mut uv = Vec::with_capacity(lp.len());
        let mut z_sum = 0.0;
        for &p in lp {
            let l = frame.to_local(p);
            let raw = if l.x * l.x + l.y * l.y > 1e-14 {
                l.y.atan2(l.x)
            } else {
                prev_a.unwrap_or(0.0)
            };
            let a = match prev_a {
                Some(pa) => unwrap_angle(pa, raw),
                None => {
                    first_a = raw;
                    raw
                }
            };
            prev_a = Some(a);
            z_sum += l.z;
            uv.push([a, l.z]);
        }
        if uv.len() < 3 {
            continue;
        }
        let closing = unwrap_angle(uv.last().unwrap()[0], first_a);
        if (closing - first_a).abs() > PI * 1.5 {
            periodic_z.push(z_sum / uv.len() as f64);
        } else {
            uv_loops.push(uv);
        }
    }
    if periodic_z.len() == 2 && uv_loops.is_empty() {
        periodic_z.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let (z0, z1) = (periodic_z[0], periodic_z[1]);
        let n = CIRCLE_SEGS_FULL;
        let mut tris = Vec::with_capacity(n * 2);
        for i in 0..n {
            let a0 = TAU * (i as f64 / n as f64);
            let a1 = TAU * ((i + 1) as f64 / n as f64);
            push_quad_tris(
                &mut tris,
                eval_cone(a0, z0),
                eval_cone(a1, z0),
                eval_cone(a1, z1),
                eval_cone(a0, z1),
                !same_sense,
            );
        }
        return tris;
    }
    // Single circular cap + apex (explicit VERTEX_LOOP apex or analytic cone tip!)
    if periodic_z.len() == 1 && uv_loops.is_empty() && (tan_a.abs() > 1e-9 || !pole_verts.is_empty()) {
        let z_base = periodic_z[0];
        let z_apex = if let Some(&pv) = pole_verts.first() {
            frame.to_local(pv).z
        } else {
            -radius / tan_a
        };
        let (z0, z1) = if z_base < z_apex { (z_base, z_apex) } else { (z_apex, z_base) };
        let n = CIRCLE_SEGS_FULL;
        let mut tris = Vec::with_capacity(n * 2);
        for i in 0..n {
            let a0 = TAU * (i as f64 / n as f64);
            let a1 = TAU * ((i + 1) as f64 / n as f64);
            push_quad_tris(
                &mut tris,
                eval_cone(a0, z0),
                eval_cone(a1, z0),
                eval_cone(a1, z1),
                eval_cone(a0, z1),
                !same_sense,
            );
        }
        return tris;
    }
    if uv_loops.is_empty() {
        return tessellate_fallback_loops(loops, same_sense);
    }
    tessellate_uv_trimmed_surface(
        uv_loops,
        TAU / CIRCLE_SEGS_FULL as f64,
        None,
        true,
        false,
        &eval_cone,
        same_sense,
    )
}

fn tessellate_spherical_face(
    loops: &[Vec<Vec3>],
    pole_verts: &[Vec3],
    frame: &Frame3,
    radius: f64,
    same_sense: bool,
) -> Vec<[Vec3; 3]> {
    if radius <= 1e-12 {
        return Vec::new();
    }
    let eval_sph = |theta: f64, phi: f64| -> Vec3 {
        let cp = phi.cos();
        frame.to_world(radius * cp * theta.cos(), radius * cp * theta.sin(), radius * phi.sin())
    };
    let mut uv_loops: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut periodic_phis: Vec<f64> = Vec::new();
    for lp in loops {
        let mut prev_a: Option<f64> = None;
        let mut first_a = 0.0;
        let mut uv = Vec::with_capacity(lp.len());
        let mut phi_sum = 0.0;
        for &p in lp {
            let l = frame.to_local(p);
            let r_xy = (l.x * l.x + l.y * l.y).sqrt();
            let phi = l.z.atan2(r_xy);
            let raw = if r_xy > 1e-12 { l.y.atan2(l.x) } else { prev_a.unwrap_or(0.0) };
            let a = match prev_a {
                Some(pa) => unwrap_angle(pa, raw),
                None => {
                    first_a = raw;
                    raw
                }
            };
            prev_a = Some(a);
            phi_sum += phi;
            uv.push([a, phi]);
        }
        if uv.len() < 3 {
            continue;
        }
        let closing = unwrap_angle(uv.last().unwrap()[0], first_a);
        if (closing - first_a).abs() > PI * 1.5 {
            periodic_phis.push(phi_sum / uv.len() as f64);
        } else {
            uv_loops.push(uv);
        }
    }
    // Spherical zone / hemisphere / cap bounded by latitude ring(s) and/or VERTEX_LOOP pole(s)
    for &pv in pole_verts {
        let l = frame.to_local(pv);
        let r_xy = (l.x * l.x + l.y * l.y).sqrt();
        periodic_phis.push(l.z.atan2(r_xy));
    }
    if !periodic_phis.is_empty() && uv_loops.is_empty() {
        periodic_phis.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let (p0, p1) = if periodic_phis.len() >= 2 {
            (periodic_phis[0], *periodic_phis.last().unwrap())
        } else if periodic_phis[0] >= 0.0 {
            (periodic_phis[0], PI * 0.5)
        } else {
            (-PI * 0.5, periodic_phis[0])
        };
        let nu = CIRCLE_SEGS_FULL;
        let nv = (((p1 - p0).abs() / PI) * 16.0).ceil().clamp(4.0, 16.0) as usize;
        let mut tris = Vec::with_capacity(nu * nv * 2);
        for i in 0..nu {
            let a0 = TAU * (i as f64 / nu as f64);
            let a1 = TAU * ((i + 1) as f64 / nu as f64);
            for j in 0..nv {
                let ph0 = p0 + (p1 - p0) * (j as f64 / nv as f64);
                let ph1 = p0 + (p1 - p0) * ((j + 1) as f64 / nv as f64);
                push_quad_tris(
                    &mut tris,
                    eval_sph(a0, ph0),
                    eval_sph(a1, ph0),
                    eval_sph(a1, ph1),
                    eval_sph(a0, ph1),
                    !same_sense,
                );
            }
        }
        return tris;
    }
    if uv_loops.is_empty() {
        return tessellate_fallback_loops(loops, same_sense);
    }
    tessellate_uv_trimmed_surface(
        uv_loops,
        TAU / CIRCLE_SEGS_FULL as f64,
        Some(PI / 16.0),
        true,
        false,
        &eval_sph,
        same_sense,
    )
}

fn tessellate_toroidal_face(
    loops: &[Vec<Vec3>],
    frame: &Frame3,
    major_r: f64,
    minor_r: f64,
    same_sense: bool,
) -> Vec<[Vec3; 3]> {
    if major_r <= 1e-12 || minor_r <= 1e-12 {
        return Vec::new();
    }
    let eval_tor = |u: f64, v: f64| -> Vec3 {
        let rr = major_r + minor_r * v.cos();
        frame.to_world(rr * u.cos(), rr * u.sin(), minor_r * v.sin())
    };
    let mut periodic_v: Vec<f64> = Vec::new();
    let mut uv_loops: Vec<Vec<[f64; 2]>> = Vec::new();
    for lp in loops {
        let mut prev_u: Option<f64> = None;
        let mut prev_v: Option<f64> = None;
        let mut first_u = 0.0;
        let mut uv = Vec::with_capacity(lp.len());
        let mut v_sum = 0.0;
        for &p in lp {
            let l = frame.to_local(p);
            let raw_u = l.y.atan2(l.x);
            let u = match prev_u {
                Some(pu) => unwrap_angle(pu, raw_u),
                None => {
                    first_u = raw_u;
                    raw_u
                }
            };
            prev_u = Some(u);
            let r_xy = (l.x * l.x + l.y * l.y).sqrt();
            let raw_v = l.z.atan2(r_xy - major_r);
            let v = match prev_v {
                Some(pv) => unwrap_angle(pv, raw_v),
                None => raw_v,
            };
            prev_v = Some(v);
            v_sum += v;
            uv.push([u, v]);
        }
        if uv.len() < 3 {
            continue;
        }
        let closing_u = unwrap_angle(uv.last().unwrap()[0], first_u);
        if (closing_u - first_u).abs() > PI * 1.5 {
            periodic_v.push(v_sum / uv.len() as f64);
        } else {
            uv_loops.push(uv);
        }
    }
    // Full 360° circular fillet ring bounded by two parallel circles (v0, v1)
    if periodic_v.len() == 2 && uv_loops.is_empty() {
        let mut v0 = periodic_v[0];
        let mut v1 = unwrap_angle(v0, periodic_v[1]);
        if v1 < v0 {
            std::mem::swap(&mut v0, &mut v1);
        }
        let nu = CIRCLE_SEGS_FULL;
        let nv = (((v1 - v0).abs() / TAU) * 16.0).ceil().clamp(3.0, 16.0) as usize;
        let mut tris = Vec::with_capacity(nu * nv * 2);
        for i in 0..nu {
            let u0 = TAU * (i as f64 / nu as f64);
            let u1 = TAU * ((i + 1) as f64 / nu as f64);
            for j in 0..nv {
                let va = v0 + (v1 - v0) * (j as f64 / nv as f64);
                let vb = v0 + (v1 - v0) * ((j + 1) as f64 / nv as f64);
                push_quad_tris(
                    &mut tris,
                    eval_tor(u0, va),
                    eval_tor(u1, va),
                    eval_tor(u1, vb),
                    eval_tor(u0, vb),
                    !same_sense,
                );
            }
        }
        return tris;
    }
    if uv_loops.is_empty() {
        return tessellate_fallback_loops(loops, same_sense);
    }
    tessellate_uv_trimmed_surface(
        uv_loops,
        TAU / CIRCLE_SEGS_FULL as f64,
        Some(TAU / 24.0),
        true,
        true,
        &eval_tor,
        same_sense,
    )
}

/// Tessellate a general trimmed parametric surface patch `(u, v) -> Vec3`.
/// Supports periodic U/V hole alignment (prevents ±π seam drops on half-cylinders/tori)
/// and 2-axis curved UV subdivision (`max_du`, optional `max_dv`) for smooth fillets & domes.
fn tessellate_uv_trimmed_surface(
    mut uv_loops: Vec<Vec<[f64; 2]>>,
    max_du: f64,
    max_dv: Option<f64>,
    periodic_u: bool,
    periodic_v: bool,
    eval: &dyn Fn(f64, f64) -> Vec3,
    same_sense: bool,
) -> Vec<[Vec3; 3]> {
    if uv_loops.is_empty() {
        return Vec::new();
    }
    // Select largest-area loop as outer boundary
    let outer_idx = uv_loops
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            signed_area_2d(a)
                .abs()
                .partial_cmp(&signed_area_2d(b).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut outer = uv_loops.remove(outer_idx);
    if signed_area_2d(&outer) < 0.0 {
        outer.reverse();
    }
    let outer_u_mid = outer.iter().map(|p| p[0]).sum::<f64>() / outer.len().max(1) as f64;
    let outer_v_mid = outer.iter().map(|p| p[1]).sum::<f64>() / outer.len().max(1) as f64;
    // Align periodic inner hole loops to the outer loop's angular wrap window (±2π)
    let holes: Vec<Vec<[f64; 2]>> = uv_loops
        .into_iter()
        .map(|h| {
            if h.is_empty() {
                return h;
            }
            let hu = h.iter().map(|p| p[0]).sum::<f64>() / h.len() as f64;
            let hv = h.iter().map(|p| p[1]).sum::<f64>() / h.len() as f64;
            let du_shift = if periodic_u { ((outer_u_mid - hu) / TAU).round() * TAU } else { 0.0 };
            let dv_shift = if periodic_v { ((outer_v_mid - hv) / TAU).round() * TAU } else { 0.0 };
            h.into_iter().map(|[u, v]| [u + du_shift, v + dv_shift]).collect()
        })
        .collect();

    // Subdivide long UV boundary segments in both U and V so chords stay tightly fitted to curvature
    let subdivide_uv_loop = |lp: &[[f64; 2]]| -> Vec<[f64; 2]> {
        let mut out = Vec::with_capacity(lp.len() * 2);
        let n = lp.len();
        for i in 0..n {
            let a = lp[i];
            let b = lp[(i + 1) % n];
            let su = ((b[0] - a[0]).abs() / max_du).ceil();
            let sv = max_dv.map_or(1.0, |dv| ((b[1] - a[1]).abs() / dv).ceil());
            let steps = su.max(sv).clamp(1.0, 16.0) as usize;
            for k in 0..steps {
                let t = k as f64 / steps as f64;
                out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            }
        }
        out
    };
    let outer_sub = subdivide_uv_loop(&outer);
    let holes_sub: Vec<Vec<[f64; 2]>> = holes.iter().map(|h| subdivide_uv_loop(h)).collect();

    let (mut u_min, mut u_max, mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &[u, v] in &outer_sub {
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }
    let u_span = u_max - u_min;
    let v_span = v_max - v_min;
    let poly_area = signed_area_2d(&outer_sub).abs();
    let bbox_area = u_span * v_span;
    let curved_u = u_span > max_du * 1.2;
    let curved_v = max_dv.is_some_and(|dv| v_span > dv * 1.2);

    if (curved_u || curved_v) && bbox_area > 1e-12 && holes_sub.is_empty() && (poly_area / bbox_area) > 0.92 {
        let nu = (u_span / max_du).ceil().clamp(2.0, CIRCLE_SEGS_FULL as f64) as usize;
        let nv = max_dv
            .map(|dv| (v_span / dv).ceil().clamp(2.0, 24.0) as usize)
            .unwrap_or(4);
        let mut tris = Vec::with_capacity(nu * nv * 2);
        for i in 0..nu {
            let u0 = u_min + u_span * (i as f64 / nu as f64);
            let u1 = u_min + u_span * ((i + 1) as f64 / nu as f64);
            for j in 0..nv {
                let v0 = v_min + v_span * (j as f64 / nv as f64);
                let v1 = v_min + v_span * ((j + 1) as f64 / nv as f64);
                push_quad_tris(
                    &mut tris,
                    eval(u0, v0),
                    eval(u1, v0),
                    eval(u1, v1),
                    eval(u0, v1),
                    !same_sense,
                );
            }
        }
        return tris;
    }

    // General trimmed patch with holes or non-rectangular border:
    if (curved_u || curved_v) && v_span > 1e-9 && (!holes_sub.is_empty() || (poly_area / bbox_area) <= 0.92) {
        let nu = (u_span / max_du).ceil().clamp(6.0, CIRCLE_SEGS_FULL as f64) as usize;
        let nv = max_dv
            .map(|dv| (v_span / dv).ceil().clamp(6.0, 24.0) as usize)
            .unwrap_or(14);
        let mut grid_tris = Vec::new();
        for i in 0..nu {
            let u0 = u_min + u_span * (i as f64 / nu as f64);
            let u1 = u_min + u_span * ((i + 1) as f64 / nu as f64);
            let um = 0.5 * (u0 + u1);
            for j in 0..nv {
                let v0 = v_min + v_span * (j as f64 / nv as f64);
                let v1 = v_min + v_span * ((j + 1) as f64 / nv as f64);
                let vm = 0.5 * (v0 + v1);
                let inside_hole = holes_sub.iter().any(|h| {
                    point_in_poly_2d([um, vm], h)
                        || (periodic_u && (point_in_poly_2d([um + TAU, vm], h) || point_in_poly_2d([um - TAU, vm], h)))
                        || (periodic_v && (point_in_poly_2d([um, vm + TAU], h) || point_in_poly_2d([um, vm - TAU], h)))
                });
                if point_in_poly_2d([um, vm], &outer_sub) && !inside_hole {
                    push_quad_tris(
                        &mut grid_tris,
                        eval(u0, v0),
                        eval(u1, v0),
                        eval(u1, v1),
                        eval(u0, v1),
                        !same_sense,
                    );
                }
            }
        }
        if !grid_tris.is_empty() {
            return grid_tris;
        }
    }

    // Exact ear-clipped UV boundary triangulation
    let merged = bridge_holes_2d(outer_sub, holes_sub);
    let idx_tris = ear_clip_2d(&merged);
    let mut out = Vec::with_capacity(idx_tris.len());
    for [i0, i1, i2] in idx_tris {
        let p0 = eval(merged[i0][0], merged[i0][1]);
        let p1 = eval(merged[i1][0], merged[i1][1]);
        let p2 = eval(merged[i2][0], merged[i2][1]);
        if (p1 - p0).cross(p2 - p0).len_sq() > 1e-22 {
            if same_sense {
                out.push([p0, p1, p2]);
            } else {
                out.push([p0, p2, p1]);
            }
        }
    }
    out
}

// ============================================================================
// 6. Public Entrypoints
// ============================================================================

/// Detect the declared STEP length unit in metres per model unit (defaults to `0.001` mm if SI MILLI,
/// `1.0` m if SI METRE, `0.0254` if INCH, etc., or `None` if undeclared).
pub fn detect_step_length_unit_meters(bytes: &[u8]) -> Option<f64> {
    let text = std::str::from_utf8(bytes).ok()?;
    let entities = parse_step_entities(text).ok()?;
    for e in entities.values() {
        if let Some(conv) = e.part_args("CONVERSION_BASED_UNIT") {
            let name = conv.first().and_then(|v| v.as_str()).unwrap_or("").to_ascii_uppercase();
            if name.contains("INCH") {
                return Some(0.0254);
            }
            if name.contains("FOOT") || name.contains("FEET") {
                return Some(0.3048);
            }
        }
        if let Some(si) = e.part_args("SI_UNIT") {
            let has_length = e.has_type("LENGTH_UNIT");
            let unit_name = si.get(1).and_then(|v| match v {
                StepVal::Enum(s) => Some(s.as_str()),
                _ => None,
            });
            if unit_name == Some("METRE") || (has_length && unit_name.is_none()) {
                let prefix = si.first().and_then(|v| match v {
                    StepVal::Enum(s) => Some(s.as_str()),
                    _ => None,
                });
                return Some(match prefix {
                    Some("MILLI") => 1e-3,
                    Some("CENTI") => 1e-2,
                    Some("MICRO") => 1e-6,
                    Some("DECI") => 1e-1,
                    Some("KILO") => 1e3,
                    _ => 1.0,
                });
            }
        }
    }
    None
}

/// Import an ISO 10303-21 STEP (`.step` / `.stp`) B-Rep or faceted solid/assembly into a `PolyMesh`.
///
/// Coordinates are kept in the STEP file's native model units (matching `write_step_bytes_with_unit`,
/// `read_stl_bytes`, and `read_obj_bytes`). Supports AP203/AP214/AP242 single parts and nested
/// SolidWorks assemblies with analytic & NURBS surfaces, holes, and styled face/solid colors.
pub fn read_step_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    if bytes.len() > MAX_STEP_BYTES {
        return Err(format!("STEP exceeds max size ({MAX_STEP_BYTES} bytes)"));
    }
    let text = String::from_utf8_lossy(bytes);
    if !text.to_ascii_uppercase().contains("ISO-10303-21") && !text.to_ascii_uppercase().contains("DATA;") {
        return Err("file does not look like an ISO-10303-21 STEP ASCII file".into());
    }

    let entities = parse_step_entities(&text)?;
    if entities.is_empty() {
        return Err("STEP DATA section contained no entities".into());
    }

    let doc = StepDoc::new(entities);
    let shell_instances = doc.collect_shell_instances();
    if shell_instances.is_empty() {
        return Err("STEP contained no solid or shell geometry".into());
    }

    // Collect all tessellated triangles with optional RGBA colors
    let mut raw_tris: Vec<([Vec3; 3], Option<[f32; 4]>)> = Vec::new();
    for (shell_id, xform, shell_col) in shell_instances {
        let Some(se) = doc.get(shell_id) else { continue };
        let face_ids = se.args.get(1).map(|v| v.as_ref_list()).unwrap_or_default();
        for fid in face_ids {
            let f_col = doc.item_colors.get(&fid).copied().or(shell_col);
            let tris = doc.tessellate_face(fid, &xform);
            for t in tris {
                if raw_tris.len() >= MAX_STEP_FACES {
                    return Err(format!("STEP exceeds max face budget ({MAX_STEP_FACES})"));
                }
                raw_tris.push((t, f_col));
            }
        }
    }

    if raw_tris.is_empty() {
        return Err("STEP shells produced no valid triangles".into());
    }

    // Compute adaptive weld tolerance from bounding box so both mm-scale and m-scale STEP files weld cleanly
    let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (tri, _) in &raw_tris {
        for &p in tri {
            bmin.x = bmin.x.min(p.x);
            bmin.y = bmin.y.min(p.y);
            bmin.z = bmin.z.min(p.z);
            bmax.x = bmax.x.max(p.x);
            bmax.y = bmax.y.max(p.y);
            bmax.z = bmax.z.max(p.z);
        }
    }
    let diag = (bmax - bmin).len().max(1e-6);
    let weld_inv = (1.0 / (diag * 1e-5).max(1e-7)).min(1e6);

    let mut mesh = PolyMesh::new();
    let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(raw_tris.len());
    let mut mat_map: HashMap<[u8; 4], u16> = HashMap::new();

    for (tri, col_opt) in raw_tris {
        let mut idxs = [0usize; 3];
        for k in 0..3 {
            let p = tri[k];
            let key = (
                (p.x * weld_inv).round() as i64,
                (p.y * weld_inv).round() as i64,
                (p.z * weld_inv).round() as i64,
            );
            idxs[k] = *weld.entry(key).or_insert_with(|| mesh.add_vert(p));
        }
        if idxs[0] == idxs[1] || idxs[1] == idxs[2] || idxs[2] == idxs[0] {
            continue;
        }
        let mat_id = if let Some(col) = col_opt {
            let ck = [
                (col[0] * 255.0).round() as u8,
                (col[1] * 255.0).round() as u8,
                (col[2] * 255.0).round() as u8,
                (col[3] * 255.0).round() as u8,
            ];
            *mat_map.entry(ck).or_insert_with(|| {
                if mesh.materials.is_empty() {
                    mesh.materials.push(Material::default());
                }
                let id = mesh.materials.len() as u16;
                let mut m = Material::default();
                m.name = format!("step_color_{id}");
                m.color = col;
                m.metallic = 0.25;
                m.roughness = 0.35;
                mesh.materials.push(m);
                id
            })
        } else {
            0
        };
        let fi = mesh.add_face(SmallVec::from_slice(&idxs), 0, Some("imported"));
        mesh.faces[fi].mat_id = mat_id;
    }

    if mesh.faces.is_empty() {
        return Err("STEP contained only degenerate faces".into());
    }
    mesh.smooth_angle_deg = Some(42.0);
    if mesh.faces.len() <= 50_000 {
        let inv = crate::invariants::MeshInvariants::compute(&mesh);
        if inv.boundary_edges == 0 && inv.signed_volume < 0.0 {
            mesh.flip_winding();
        }
    }
    Ok(mesh)
}
