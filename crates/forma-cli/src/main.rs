//! forma: Unix-composable headless 3D modeling, physically-based path tracing & cinema CLI for AI agents.
//!
//! Usage:
//!   forma eval [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--strict|--no-strict] [--json] [--scene] [--out FILE] [--render PNG] [--draw SVG] [file|-]
//!   forma render [--scene] [--mode preview|pbr|clay|wireframe] [--size 512] [--width W --height H] [--samples 32] [--frame F --total-frames N --fps 30] [--view quad|front|back|right|left|top|iso] --out preview.png [file|-]
//!   forma film [--width 1280] [--height 720] [--fps 30] [--frames 1..180] [--samples 24] [--mode pbr|clay|wireframe] [--breakdown] [--audio score.wav] --out commercial.mp4 [file|-]
//!   forma draw [--scene] --out blueprint.svg [file|-]
//!   forma spec [--dialect pipe|compact] [--topic TOPIC] [--gbnf]
//!   forma version | --version | -V

use forma_core::audio::{synthesize_audio, write_wav};
use forma_core::pathtrace::{active_compute_backend, effective_cpu_threads, set_max_cpu_threads};
use forma_core::postfx::{compose_laser_wipe, draw_hud_badge};
use forma_core::video::{encode_jpeg_rgb, write_video};
use forma_core::{AudioCue, ComputeDevice, RenderMode, Scene, Unit};
use forma_lang::{eval_script, eval_script_fast, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE, SPEC_PIPE_GBNF};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::Instant;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "forma {VERSION} — pure-Rust headless 3D CAD, PBR path tracer & cinema engine for AI agents\n\
         \n\
         USAGE:\n\
           forma eval [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--strict|--no-strict] [--json] [--scene] [--out path.(glb|obj|stl|3mf|step|blend)] [--render preview.png] [--mode preview|pbr|clay|wireframe] [--device auto|gpu|cpu] [--threads N] [--width W --height H --samples N] [--size 512] [--view quad|front|back|right|left|top|iso] [--draw blueprint.svg] [file|-]\n\
           forma render [--scene] [--mode preview|pbr|clay|wireframe] [--device auto|gpu|cpu] [--threads N] [--width W --height H] [--samples 32] [--frame F] [--total-frames N] [--fps 30] [--no-denoise] [--size 512] [--view quad|...] --out out.png [file|-]\n\
           forma film [--device auto|gpu|cpu] [--threads N] [--width 1280] [--height 720] [--fps 30] [--frames 1..180] [--samples 24] [--mode pbr|clay|wireframe] [--breakdown] [--quality 93] [--no-denoise] [--audio out.wav] --out commercial.(mp4|mov) [file|-]\n\
           forma draw [--scene] --out blueprint.svg [file|-]\n\
           forma spec [--dialect pipe|compact] [--topic TOPIC] [--gbnf]\n\
           forma version | --version | -V\n\
           forma --help\n\
         \n\
         ENV:\n\
           FORMA_THREADS=N  Limit CPU rendering threads (overridden by --threads N; prevents saturating shared servers)\n\
         \n\
         EXIT CODES:\n\
           0  Success\n\
           1  Script, I/O, or export error\n\
           2  Invalid CLI usage or flag\n\
           3  Strict manifold/invariant check failed\n\
         \n\
         Zero external runtime dependencies: native All-GPU Apple Metal Compute SAH-BVH GGX path tracer\n\
         & GPU A-Trous denoiser (with multi-threaded CPU fallback), AgX, starlight glare, audio & MOV/MP4."
    );
}

fn parse_frame_range(s: &str) -> Result<(usize, usize), String> {
    if let Some((a, b)) = s.split_once("..=").or_else(|| s.split_once("..")).or_else(|| s.split_once('-')) {
        let start: usize = a.trim().parse().map_err(|_| format!("invalid frame start '{a}'"))?;
        let end: usize = b.trim().parse().map_err(|_| format!("invalid frame end '{b}'"))?;
        if start == 0 || end < start {
            return Err(format!("invalid frame range '{s}' (must be 1-based with start <= end)"));
        }
        Ok((start, end))
    } else {
        let count: usize = s.trim().parse().map_err(|_| format!("invalid frame count '{s}'"))?;
        if count == 0 {
            return Err("frame count must be >= 1".into());
        }
        Ok((1, count))
    }
}

fn inject_time_vars(scene: &mut Scene, frame: usize, total_frames: usize, fps: u32) {
    let f = frame as f64;
    let total = total_frames.max(1) as f64;
    let fps_f = fps.max(1) as f64;
    let t = if total_frames <= 1 {
        0.0
    } else {
        (f - 1.0) / (total - 1.0)
    };
    scene.set_scalar("frame", f);
    scene.set_scalar("total_frames", total);
    scene.set_scalar("fps", fps_f);
    scene.set_scalar("time", (f - 1.0) / fps_f);
    scene.set_scalar("t", t);
}

fn read_script_source(in_file: Option<&str>) -> String {
    match in_file {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                eprintln!("ERR: stdin read failed: {e}");
                process::exit(1);
            }
            buf
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERR: cannot read '{path}': {e}");
                process::exit(1);
            }
        },
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }

    match args[0].as_str() {
        "version" | "--version" | "-V" => {
            println!("forma {VERSION}");
            return;
        }
        "spec" => {
            let mut dialect = Dialect::Pipe;
            let mut gbnf = false;
            let mut topic: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--dialect" | "-d" => {
                        if i + 1 >= args.len() {
                            eprintln!("ERR: --dialect requires value (pipe|compact)");
                            process::exit(2);
                        }
                        dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                            eprintln!("ERR: {e}");
                            process::exit(2);
                        });
                        i += 2;
                    }
                    "--topic" | "-t" => {
                        if i + 1 >= args.len() {
                            eprintln!("ERR: --topic requires value (deform|curves|uv|remesh|scene|cinema)");
                            process::exit(2);
                        }
                        topic = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--gbnf" => {
                        gbnf = true;
                        i += 1;
                    }
                    arg if arg.starts_with('-') => {
                        eprintln!("ERR: unknown flag '{arg}' for `forma spec`. Run `forma --help`.");
                        process::exit(2);
                    }
                    arg if topic.is_none() => {
                        topic = Some(arg.to_string());
                        i += 1;
                    }
                    arg => {
                        eprintln!("ERR: unexpected argument '{arg}' for `forma spec`. Run `forma --help`.");
                        process::exit(2);
                    }
                }
            }
            if let Some(t) = topic {
                match spec_topic(&t) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    }
                }
            } else if gbnf {
                println!("{SPEC_PIPE_GBNF}");
            } else {
                println!(
                    "{}",
                    match dialect {
                        Dialect::Pipe => SPEC_PIPE,
                        Dialect::Compact => SPEC_COMPACT,
                    }
                );
            }
            return;
        }
        "eval" | "render" | "draw" | "film" => {}
        other => {
            eprintln!("ERR: unknown subcommand '{other}'. Run `forma --help`.");
            process::exit(2);
        }
    }

    let cmd = args[0].as_str();
    let is_render_cmd = cmd == "render";
    let is_draw_cmd = cmd == "draw";
    let is_film_cmd = cmd == "film";

    let mut dialect = Dialect::Pipe;
    let mut unit: Option<Unit> = None;
    let mut strict = true;
    let mut as_json = false;
    let mut export_scene = is_film_cmd;
    let mut out_path: Option<PathBuf> = None;
    let mut render_path: Option<PathBuf> = None;
    let mut draw_path: Option<PathBuf> = None;
    let mut audio_path: Option<PathBuf> = None;
    let mut render_size: usize = 512;
    let mut width: Option<usize> = None;
    let mut height: Option<usize> = None;
    let mut samples: usize = if is_film_cmd { 24 } else { 32 };
    let mut render_mode_str: String = if is_film_cmd { "pbr".into() } else { "preview".into() };
    let mut render_view: String = "quad".into();
    let mut frame_range: (usize, usize) = (1, 180);
    let mut single_frame: usize = 1;
    let mut total_frames_opt: Option<usize> = None;
    let mut fps: u32 = 30;
    let mut breakdown = false;
    let mut jpeg_quality: u8 = 93;
    let mut force_no_denoise = false;
    let mut compute_device = ComputeDevice::Auto;
    let mut in_file: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dialect" | "-d" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --dialect requires value (pipe|compact)");
                    process::exit(2);
                }
                dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--unit" | "-u" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --unit requires value (m|cm|mm|um|in|ft)");
                    process::exit(2);
                }
                unit = Some(Unit::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--out" | "-o" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --out requires path");
                    process::exit(2);
                }
                if is_render_cmd {
                    render_path = Some(PathBuf::from(&args[i + 1]));
                } else if is_draw_cmd {
                    draw_path = Some(PathBuf::from(&args[i + 1]));
                } else {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                }
                i += 2;
            }
            "--render" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --render requires PNG path");
                    process::exit(2);
                }
                render_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--draw" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --draw requires SVG path");
                    process::exit(2);
                }
                draw_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--audio" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --audio requires WAV path");
                    process::exit(2);
                }
                audio_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--mode" | "-m" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --mode requires value (preview|pbr|clay|wireframe)");
                    process::exit(2);
                }
                render_mode_str = args[i + 1].to_lowercase();
                i += 2;
            }
            "--device" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --device requires value (auto|gpu|cpu)");
                    process::exit(2);
                }
                compute_device = ComputeDevice::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--threads" | "-j" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --threads requires positive integer");
                    process::exit(2);
                }
                let n: usize = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --threads '{}'", args[i + 1]);
                    process::exit(2);
                });
                if n == 0 {
                    eprintln!("ERR: --threads must be >= 1");
                    process::exit(2);
                }
                set_max_cpu_threads(Some(n));
                i += 2;
            }
            "--size" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --size requires pixel integer");
                    process::exit(2);
                }
                render_size = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --size '{}'", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--width" | "-W" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --width requires integer");
                    process::exit(2);
                }
                width = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --width '{}'", args[i + 1]);
                    process::exit(2);
                }));
                i += 2;
            }
            "--height" | "-H" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --height requires integer");
                    process::exit(2);
                }
                height = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --height '{}'", args[i + 1]);
                    process::exit(2);
                }));
                i += 2;
            }
            "--samples" | "-s" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --samples requires integer");
                    process::exit(2);
                }
                samples = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --samples '{}'", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--frames" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --frames requires start..end or count");
                    process::exit(2);
                }
                frame_range = parse_frame_range(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--frame" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --frame requires integer");
                    process::exit(2);
                }
                single_frame = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --frame '{}'", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--total-frames" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --total-frames requires integer");
                    process::exit(2);
                }
                total_frames_opt = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --total-frames '{}'", args[i + 1]);
                    process::exit(2);
                }));
                i += 2;
            }
            "--fps" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --fps requires integer");
                    process::exit(2);
                }
                fps = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --fps '{}'", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--quality" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --quality requires 1..100");
                    process::exit(2);
                }
                jpeg_quality = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --quality '{}'", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--breakdown" => {
                breakdown = true;
                i += 1;
            }
            "--no-denoise" => {
                force_no_denoise = true;
                i += 1;
            }
            "--view" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --view requires value (quad|front|back|right|left|top|iso)");
                    process::exit(2);
                }
                render_view = args[i + 1].clone();
                i += 2;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                strict = false;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--scene" => {
                export_scene = true;
                i += 1;
            }
            arg if arg.starts_with('-') && arg != "-" => {
                eprintln!("ERR: unknown flag '{arg}'. Run `forma --help`.");
                process::exit(2);
            }
            arg => {
                if in_file.is_some() {
                    eprintln!("ERR: unexpected extra input file '{arg}' (only one script file is accepted)");
                    process::exit(2);
                }
                in_file = Some(arg.to_string());
                i += 1;
            }
        }
    }

    if is_render_cmd && render_path.is_none() {
        eprintln!("ERR: `forma render` requires `--out preview.png`");
        process::exit(2);
    }
    if is_draw_cmd && draw_path.is_none() {
        eprintln!("ERR: `forma draw` requires `--out blueprint.svg`");
        process::exit(2);
    }
    if is_film_cmd && out_path.is_none() {
        eprintln!("ERR: `forma film` requires `--out commercial.mp4` (or `.mov`)");
        process::exit(2);
    }

    let src = read_script_source(in_file.as_deref());

    // =========================================================================
    // `forma film` — Standalone Pure-Rust Animation, Breakdown & Video Masterer
    // =========================================================================
    if is_film_cmd {
        let out_file = out_path.unwrap();
        let w = width.unwrap_or(1280);
        let h = height.unwrap_or(720);
        let mode = RenderMode::parse(&render_mode_str).unwrap_or_else(|e| {
            eprintln!("ERR: {e}");
            process::exit(2);
        });
        let (f_start, f_end) = frame_range;
        let total = total_frames_opt.unwrap_or(f_end);
        let n_frames = f_end - f_start + 1;
        let backend_name = active_compute_backend(compute_device);
        eprintln!(
            "forma film: backend={} | {}x{} @ {}fps | frames {}..={} | {} spp{}",
            backend_name,
            w,
            h,
            fps,
            f_start,
            f_end,
            samples,
            if breakdown { " | breakdown" } else { "" }
        );
        let t0 = Instant::now();

        let mut jpeg_frames: Vec<Vec<u8>> = Vec::with_capacity(n_frames);
        let mut last_cues: Vec<AudioCue> = Vec::new();

        #[cfg(target_os = "macos")]
        let use_hetero_pipeline = !breakdown
            && n_frames >= 2
            && compute_device != ComputeDevice::Cpu
            && forma_core::gpu_metal::metal_device_summary().is_some();
        #[cfg(not(target_os = "macos"))]
        let use_hetero_pipeline = false;

        #[cfg(target_os = "macos")]
        if use_hetero_pipeline {
            // =========================================================================
            // True Heterogeneous All-CPU + All-GPU Work-Stealing Async Film Pipeline!
            // - Prefetch CPU threads pre-build upcoming scenes + parallel SAH-BVHs off the GPU critical path
            // - Metal GPU Stream runs zero-bubble back-to-back single-command-buffer GPU frames
            // - Async JPEG thread encodes completed GPU frames while GPU already traces frame N+1
            // - In Auto/Hybrid mode, ALL remaining CPU cores simultaneously steal & trace whole frames
            //   (finished with unified 3ms Metal GPU Post-FX for 100% seamless frame-to-frame parity!)
            // =========================================================================
            let n_cpu = effective_cpu_threads(4);
            let run_cpu_worker = compute_device == ComputeDevice::Auto && n_cpu >= 4 && n_frames >= 4;
            let prefetch_workers = if run_cpu_worker { 2usize } else { 2usize.min(n_cpu.max(1)) };
            let cpu_trace_threads = if run_cpu_worker {
                n_cpu.saturating_sub(prefetch_workers + 2).max(2)
            } else {
                0
            };

            let next_idx = AtomicUsize::new(0);
            let done_count = AtomicUsize::new(0);
            let gpu_done = AtomicUsize::new(0);
            let cpu_done = AtomicUsize::new(0);
            let abort = AtomicBool::new(false);
            let first_err: Mutex<Option<String>> = Mutex::new(None);
            let cues_slot: Mutex<Option<Vec<AudioCue>>> = Mutex::new(None);
            let slots: Mutex<Vec<Option<Vec<u8>>>> = Mutex::new(vec![None; n_frames]);

            let build_frame = |idx: usize| -> Result<forma_core::pathtrace::PreparedFrame, String> {
                let f = f_start + idx;
                let mut scene = Scene::new();
                scene.strict_manifold = strict;
                if let Some(u) = unit {
                    scene.unit = u;
                }
                inject_time_vars(&mut scene, f, total, fps);
                if strict {
                    eval_script(&mut scene, dialect, &src).map(|_| ())?;
                } else {
                    eval_script_fast(&mut scene, dialect, &src)?;
                }
                if force_no_denoise {
                    scene.studio.post.denoise = false;
                }
                if idx == 0 {
                    *cues_slot.lock().unwrap() = Some(scene.studio.audio_cues.clone());
                }
                scene
                    .prepare_pbr_frame(None, mode)
                    .map_err(|e| format!("prepare frame {f}: {e}"))
            };

            let record_done = |idx: usize, jpg: Vec<u8>, is_gpu: bool| {
                slots.lock().unwrap()[idx] = Some(jpg);
                if is_gpu {
                    gpu_done.fetch_add(1, Ordering::Relaxed);
                } else {
                    cpu_done.fetch_add(1, Ordering::Relaxed);
                }
                let done = done_count.fetch_add(1, Ordering::Relaxed) + 1;
                if done % 10 == 0 || done == n_frames {
                    let g = gpu_done.load(Ordering::Relaxed);
                    let c = cpu_done.load(Ordering::Relaxed);
                    if run_cpu_worker {
                        eprintln!(
                            "forma film: frame {done}/{n_frames} ({:.1}s elapsed | GPU={g} CPU={c})",
                            t0.elapsed().as_secs_f64()
                        );
                    } else {
                        eprintln!(
                            "forma film: frame {done}/{n_frames} ({:.1}s elapsed)",
                            t0.elapsed().as_secs_f64()
                        );
                    }
                }
            };

            let set_err = |msg: String| {
                abort.store(true, Ordering::Relaxed);
                let mut g = first_err.lock().unwrap();
                if g.is_none() {
                    *g = Some(msg);
                }
            };

            let (tx_prep, rx_prep) = mpsc::sync_channel::<(usize, forma_core::pathtrace::PreparedFrame)>(2);
            let (tx_jpg, rx_jpg) = mpsc::sync_channel::<(usize, Vec<u8>)>(3);

            std::thread::scope(|scope| {
                // 1. CPU Prefetch Threads feeding Metal GPU continuously (zero GPU bubbles!)
                for _ in 0..prefetch_workers {
                    let tx = tx_prep.clone();
                    let next_ref = &next_idx;
                    let abort_ref = &abort;
                    let build_ref = &build_frame;
                    let err_ref = &set_err;
                    scope.spawn(move || loop {
                        if abort_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_frames {
                            break;
                        }
                        match build_ref(idx) {
                            Ok(pf) => {
                                if tx.send((idx, pf)).is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                err_ref(e);
                                break;
                            }
                        }
                    });
                }
                drop(tx_prep);

                // 2. Async JPEG Encoder Thread for completed Metal GPU frames
                let rec_jpg = &record_done;
                let jpg_handle = scope.spawn(move || {
                    for (idx, rgb) in rx_jpg {
                        let jpg = encode_jpeg_rgb(w, h, &rgb, jpeg_quality);
                        rec_jpg(idx, jpg, true);
                    }
                });

                // 3. Concurrent All-CPU Work-Stealing Render Stream (runs simultaneously alongside Metal GPU!)
                let cpu_handle = if run_cpu_worker {
                    let next_ref = &next_idx;
                    let abort_ref = &abort;
                    let build_ref = &build_frame;
                    let err_ref = &set_err;
                    let rec_cpu = &record_done;
                    let gpu_done_ref = &gpu_done;
                    let cpu_done_ref = &cpu_done;
                    Some(scope.spawn(move || loop {
                        if abort_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        // Dynamic throughput tail-guard: stop stealing whole frames near film end so zero CPU tail stall!
                        let cur = next_ref.load(Ordering::Relaxed);
                        let g_cnt = gpu_done_ref.load(Ordering::Relaxed);
                        let c_cnt = cpu_done_ref.load(Ordering::Relaxed);
                        let tail_guard = if c_cnt > 0 {
                            (g_cnt / c_cnt).clamp(4, 16) + 1
                        } else {
                            10
                        };
                        if cur + tail_guard >= n_frames {
                            break;
                        }
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_frames {
                            break;
                        }
                        match build_ref(idx) {
                            Ok(pf) => match pf.render_cpu_only(w, h, samples, Some(cpu_trace_threads)) {
                                Ok(rgb) => {
                                    let jpg = encode_jpeg_rgb(w, h, &rgb, jpeg_quality);
                                    rec_cpu(idx, jpg, false);
                                }
                                Err(e) => {
                                    err_ref(format!("cpu frame {}: {e}", f_start + idx));
                                    break;
                                }
                            },
                            Err(e) => {
                                err_ref(e);
                                break;
                            }
                        }
                    }))
                } else {
                    None
                };

                // 4. Dedicated Zero-Bubble Metal GPU Dispatch Loop on Main Thread
                for (idx, pf) in rx_prep {
                    if abort.load(Ordering::Relaxed) {
                        break;
                    }
                    match pf.render_gpu_only(w, h, samples) {
                        Ok(rgb) => {
                            if tx_jpg.send((idx, rgb)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            set_err(format!("gpu frame {}: {e}", f_start + idx));
                            break;
                        }
                    }
                }
                drop(tx_jpg);

                let _ = jpg_handle.join();
                if let Some(ch) = cpu_handle {
                    let _ = ch.join();
                }
            });

            if let Some(err) = first_err.into_inner().unwrap() {
                eprintln!("ERR: {err}");
                process::exit(1);
            }
            if let Some(cues) = cues_slot.into_inner().unwrap() {
                last_cues = cues;
            }
            let filled = slots.into_inner().unwrap();
            for (idx, opt) in filled.into_iter().enumerate() {
                match opt {
                    Some(jpg) => jpeg_frames.push(jpg),
                    None => {
                        eprintln!("ERR: internal pipeline missing frame {}", f_start + idx);
                        process::exit(1);
                    }
                }
            }
        }

        if !use_hetero_pipeline {
        for (idx, f) in (f_start..=f_end).enumerate() {
            let mut scene = Scene::new();
            scene.strict_manifold = strict;
            if let Some(u) = unit {
                scene.unit = u;
            }
            inject_time_vars(&mut scene, f, total, fps);
            let eval_res = if strict {
                eval_script(&mut scene, dialect, &src).map(|_| ())
            } else {
                eval_script_fast(&mut scene, dialect, &src)
            };
            if let Err(e) = eval_res {
                eprintln!("ERR: frame {f}: {e}");
                process::exit(1);
            }
            if force_no_denoise {
                scene.studio.post.denoise = false;
            }
            if idx == 0 {
                last_cues = scene.studio.audio_cues.clone();
            }

            let rgb = if breakdown {
                // Automatic @leaf_sanren style Clay -> Wireframe -> PBR laser-scan breakdown intro!
                // First 1/3 of frames (up to 135 frames) executes the 3-stage laser wipe; remainder is pure PBR.
                let intro_n = n_frames.min(135);
                if idx < intro_n {
                    let p1 = (intro_n as f32 * 0.26) as usize;
                    let w1 = (intro_n as f32 * 0.14).max(6.0) as usize;
                    let p2 = (intro_n as f32 * 0.58) as usize;
                    let w2 = w1;
                    let clay_spp = (samples / 2).max(6);
                    let wire_spp = (samples / 3).max(4);
                    if idx < p1 {
                        let mut c = scene
                            .render_pbr_rgb_with_device(None, w, h, clay_spp, RenderMode::Clay, compute_device)
                            .unwrap_or_else(|e| {
                                eprintln!("ERR: clay frame {f}: {e}");
                                process::exit(1);
                            });
                        let fade = (idx as f32 / 10.0).min(1.0);
                        draw_hud_badge(&mut c, w, h, "01 / CLAY MODEL", "PURE-RUST PARAMETRIC CAD GEOMETRY", fade);
                        c
                    } else if idx < p1 + w1 {
                        let u = (idx - p1) as f32 / (w1.saturating_sub(1).max(1)) as f32;
                        let scan_x = u * u * (3.0 - 2.0 * u);
                        let mut c = scene
                            .render_pbr_rgb_with_device(None, w, h, clay_spp, RenderMode::Clay, compute_device)
                            .unwrap_or_else(|e| {
                                eprintln!("ERR: clay frame {f}: {e}");
                                process::exit(1);
                            });
                        let mut wr = scene
                            .render_pbr_rgb_with_device(None, w, h, wire_spp, RenderMode::Wireframe, compute_device)
                            .unwrap_or_else(|e| {
                                eprintln!("ERR: wireframe frame {f}: {e}");
                                process::exit(1);
                            });
                        draw_hud_badge(&mut c, w, h, "01 / CLAY MODEL", "PURE-RUST PARAMETRIC CAD GEOMETRY", 1.0);
                        draw_hud_badge(&mut wr, w, h, "02 / CAD WIREFRAME", "SAH-BVH WATERTIGHT TOPOLOGY", 1.0);
                        compose_laser_wipe(&wr, &c, w, h, scan_x, [0.80, 0.93, 1.0])
                    } else if idx < p2 {
                        let mut wr = scene
                            .render_pbr_rgb_with_device(None, w, h, wire_spp, RenderMode::Wireframe, compute_device)
                            .unwrap_or_else(|e| {
                                eprintln!("ERR: wireframe frame {f}: {e}");
                                process::exit(1);
                            });
                        draw_hud_badge(&mut wr, w, h, "02 / CAD WIREFRAME", "SAH-BVH WATERTIGHT TOPOLOGY", 1.0);
                        wr
                    } else if idx < p2 + w2 {
                        let u = (idx - p2) as f32 / (w2.saturating_sub(1).max(1)) as f32;
                        let scan_x = u * u * (3.0 - 2.0 * u);
                        let mut wr = scene
                            .render_pbr_rgb_with_device(None, w, h, wire_spp, RenderMode::Wireframe, compute_device)
                            .unwrap_or_else(|e| {
                                eprintln!("ERR: wireframe frame {f}: {e}");
                                process::exit(1);
                            });
                        let mut hr = scene
                            .render_pbr_rgb_with_device(None, w, h, samples, RenderMode::Pbr, compute_device)
                            .unwrap_or_else(|e| {
                                eprintln!("ERR: pbr frame {f}: {e}");
                                process::exit(1);
                            });
                        draw_hud_badge(&mut wr, w, h, "02 / CAD WIREFRAME", "SAH-BVH WATERTIGHT TOPOLOGY", 1.0);
                        draw_hud_badge(&mut hr, w, h, "03 / PBR PATH TRACE", "GPU METAL GGX · AGX · STARLIGHT", 1.0);
                        compose_laser_wipe(&hr, &wr, w, h, scan_x, [0.94, 0.97, 1.0])
                    } else {
                        let mut hr = scene
                            .render_pbr_rgb_with_device(None, w, h, samples, RenderMode::Pbr, compute_device)
                            .unwrap_or_else(|e| {
                                eprintln!("ERR: pbr frame {f}: {e}");
                                process::exit(1);
                            });
                        let rem = intro_n.saturating_sub(idx);
                        let alpha = if rem < 12 { rem as f32 / 12.0 } else { 1.0 };
                        draw_hud_badge(&mut hr, w, h, "03 / PBR PATH TRACE", "GPU METAL GGX · AGX · STARLIGHT", alpha);
                        hr
                    }
                } else {
                    scene
                        .render_pbr_rgb_with_device(None, w, h, samples, mode, compute_device)
                        .unwrap_or_else(|e| {
                            eprintln!("ERR: render frame {f}: {e}");
                            process::exit(1);
                        })
                }
            } else {
                scene
                    .render_pbr_rgb_with_device(None, w, h, samples, mode, compute_device)
                    .unwrap_or_else(|e| {
                        eprintln!("ERR: render frame {f}: {e}");
                        process::exit(1);
                    })
            };

            jpeg_frames.push(encode_jpeg_rgb(w, h, &rgb, jpeg_quality));
            if (idx + 1) % 10 == 0 || idx + 1 == n_frames {
                eprintln!(
                    "forma film: frame {}/{} ({:.1}s elapsed)",
                    idx + 1,
                    n_frames,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        }

        let dur_s = n_frames as f64 / (fps.max(1) as f64);
        let audio_pcm = if !last_cues.is_empty() {
            let pcm = synthesize_audio(&last_cues, dur_s);
            if let Some(ref wp) = audio_path {
                if let Err(e) = write_wav(wp, &pcm) {
                    eprintln!("ERR: wav write failed: {e}");
                    process::exit(1);
                }
            }
            Some(pcm)
        } else {
            None
        };

        match write_video(
            &out_file,
            w as u16,
            h as u16,
            fps,
            &jpeg_frames,
            audio_pcm.as_deref(),
        ) {
            Ok(codec_info) => {
                println!(
                    "OK [{:.2}s] film {}x{} @ {}fps ({} frames, {} spp, {}) -> {} [{}]",
                    t0.elapsed().as_secs_f64(),
                    w,
                    h,
                    fps,
                    n_frames,
                    samples,
                    backend_name,
                    out_file.display(),
                    codec_info
                );
            }
            Err(e) => {
                eprintln!("ERR: {e}");
                process::exit(1);
            }
        }
        return;
    }

    // =========================================================================
    // `forma eval` / `forma render` / `forma draw`
    // =========================================================================
    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    if let Some(u) = unit {
        scene.unit = u;
    }
    if single_frame > 1 || total_frames_opt.is_some() {
        inject_time_vars(&mut scene, single_frame, total_frames_opt.unwrap_or(single_frame), fps);
    }

    let eval_res = if !strict && !as_json && render_path.is_some() && out_path.is_none() && draw_path.is_none() {
        eval_script_fast(&mut scene, dialect, &src).map(|()| forma_core::Observation {
            ok: true,
            elapsed_ms: 0.0,
            parts: std::collections::BTreeMap::new(),
            diff: String::new(),
            warnings: Vec::new(),
            text: format!("OK (fast render eval, parts={})", scene.part_names().len()),
        })
    } else {
        eval_script(&mut scene, dialect, &src)
    };
    match eval_res {
        Ok(obs) => {
            if force_no_denoise {
                scene.studio.post.denoise = false;
            }
            if let Some(ref out) = out_path {
                if export_scene {
                    if let Err(e) = scene.export_scene_path(out) {
                        eprintln!("ERR: scene export failed: {e}");
                        process::exit(1);
                    }
                } else if let Err(e) = scene.export(out, None) {
                    eprintln!("ERR: export failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref png) = render_path {
                let res = if render_mode_str == "preview" {
                    if export_scene {
                        scene.render_preview_scene_view(png, render_size, &render_view)
                    } else {
                        scene.render_preview_view(png, None, render_size, &render_view)
                    }
                } else {
                    let mode = RenderMode::parse(&render_mode_str).unwrap_or_else(|e| {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    });
                    let rw = width.unwrap_or(1280);
                    let rh = height.unwrap_or(720);
                    let rt0 = Instant::now();
                    let backend = active_compute_backend(compute_device);
                    let r = scene.render_pbr_png_with_device(png, None, rw, rh, samples, mode, compute_device);
                    if r.is_ok() && !as_json {
                        eprintln!(
                            "forma render: {}x{} {} spp ({:?}) on {} in {:.3}s -> {}",
                            rw,
                            rh,
                            samples,
                            mode,
                            backend,
                            rt0.elapsed().as_secs_f64(),
                            png.display()
                        );
                    }
                    r
                };
                if let Err(e) = res {
                    eprintln!("ERR: render failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref svg) = draw_path {
                let res = if export_scene {
                    scene.export_blueprint_svg_scene(svg)
                } else {
                    scene.export_blueprint_svg(svg, None)
                };
                if let Err(e) = res {
                    eprintln!("ERR: draw failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref wp) = audio_path {
                if !scene.studio.audio_cues.is_empty() {
                    let dur_s = total_frames_opt.unwrap_or(180) as f64 / fps.max(1) as f64;
                    let pcm = synthesize_audio(&scene.studio.audio_cues, dur_s);
                    if let Err(e) = write_wav(wp, &pcm) {
                        eprintln!("ERR: wav write failed: {e}");
                        process::exit(1);
                    }
                }
            }
            if as_json {
                println!("{}", serde_json::to_string(&obs).unwrap());
            } else {
                println!("{}", obs.text);
            }
            if strict && !obs.ok {
                process::exit(3);
            }
        }
        Err(e) => {
            if as_json {
                println!("{}", serde_json::json!({ "ok": false, "error": e }));
            } else {
                eprintln!("ERR: {e}");
            }
            process::exit(1);
        }
    }
}
