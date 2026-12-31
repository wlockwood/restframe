//! Dynamic ONNX inference for separate SuperPoint, LightGlue and MODNet graphs.
//! The model file and tensor contracts are documented in README.md.
use crate::{
    engine::pipeline::{FrameBuffer, TrackFrame},
    panogif::ForegroundMask,
};
use ort::{session::Session, value::Tensor};
use std::{collections::VecDeque, path::Path, sync::OnceLock};

/// Whether ONNX Runtime loads. Tried once, on the first call.
pub(crate) fn runtime_ready() -> bool {
    // Explicit initialization is fallible, unlike implicit runtime loading.
    static READY: OnceLock<bool> = OnceLock::new();
    *READY.get_or_init(|| {
        let name = libloading::library_filename("onnxruntime");
        let lib = std::env::var_os("ORT_DYLIB_PATH").filter(|path| !path.is_empty()).unwrap_or(name);
        // `ort` looks beside the program first, so check the same file it will load.
        let lib = std::env::current_exe().ok()
            .and_then(|exe| Some(exe.parent()?.join(&lib)))
            .filter(|path| path.is_file())
            .unwrap_or_else(|| lib.into());
        let loaded = check_runtime(&lib)
            .and_then(|()| ort::init_from(&lib).map_err(|e| e.to_string()));
        match loaded {
            Ok(env) => {
                env.commit();
                true
            }
            Err(reason) => {
                eprintln!(
                    "ONNX Runtime unavailable, using classical tracking and masking ({reason}). \
                     Set ORT_DYLIB_PATH to version 1.{} or newer.",
                    ort::MINOR_VERSION,
                );
                false
            }
        }
    })
}

/// Whether `ort` will accept this library.
///
/// `ort` creates its errors through the runtime, so reporting that the runtime
/// did not load tries to load it again and hangs. Windows ships an old
/// onnxruntime.dll in System32, which makes that the usual case without
/// `ORT_DYLIB_PATH`.
fn check_runtime(path: &Path) -> Result<(), String> {
    // SAFETY: loading runs the library's own start-up code, which `ort` would
    // do anyway. The signature is ONNX Runtime's stable entry point, and the
    // version string is static.
    let version = unsafe {
        let lib = libloading::Library::new(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let base = lib.get::<unsafe extern "C" fn() -> *const ort::sys::OrtApiBase>(b"OrtGetApiBase")
            .map_err(|_| format!("{} is not ONNX Runtime", path.display()))?();
        if base.is_null() {
            return Err(format!("{} has no API", path.display()));
        }
        let version = std::ffi::CStr::from_ptr(((*base).GetVersionString)()).to_string_lossy().into_owned();
        // Unloading a runtime is not safe in general, and `ort` needs it next.
        std::mem::forget(lib);
        version
    };
    let mut parts = version.split('.').map(|part| part.parse::<u32>().unwrap_or(0));
    let found = (parts.next().unwrap_or(0), parts.next().unwrap_or(0));
    if found < (1, ort::MINOR_VERSION) {
        return Err(format!("{} is version {version}", path.display()));
    }
    Ok(())
}

fn session(path: &Path) -> Option<Session> {
    if !path.is_file() || !runtime_ready() {
        return None;
    }
    // TEFFY_ML_DEVICE=cpu skips CUDA. A CPU-only runtime falls back on its own.
    if std::env::var_os("TEFFY_ML_DEVICE").is_none_or(|v| v != "cpu") {
        match open(path, true) {
            Ok(session) => return Some(session),
            Err(e) => eprintln!(
                "CUDA unavailable, running {} on the CPU ({e})",
                path.display()
            ),
        }
    }
    open(path, false)
        .map_err(|e| eprintln!("Could not open {} ({e})", path.display()))
        .ok()
}

fn open(path: &Path, cuda: bool) -> ort::Result<Session> {
    let threads = std::env::var("TEFFY_ML_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| if cuda { 2 } else { cpu_threads() });
    let mut builder = Session::builder()?.with_intra_threads(threads)?;
    if cuda {
        preload_cudnn()?;
        builder = builder
            .with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])?;
    }
    builder.commit_from_file(path)
}

/// Three eighths of the logical CPUs, from 2 to 12. Tuned on a 16-core,
/// 32-thread desktop, where exports slowed down with 8 or fewer.
fn cpu_threads() -> usize {
    std::thread::available_parallelism().map_or(2, |n| (n.get() * 3 / 8).clamp(2, 12))
}

/// ONNX Runtime loads cuDNN by bare name, on first inference. Without this a
/// session opens fine, then every convolution fails.
fn preload_cudnn() -> ort::Result<()> {
    if !cfg!(windows) {
        return Ok(());
    }
    let dir = std::env::var_os("ORT_DYLIB_PATH")
        .and_then(|lib| Some(Path::new(&lib).parent()?.to_path_buf()))
        .filter(|dir| dir.join("cudnn64_9.dll").is_file());
    // Without a copy beside the runtime, leave it to the system search path.
    match dir {
        Some(dir) => {
            ort::ep::cuda::preload_dylibs(None, Some(&dir))?;
            // Added after ort's list was written. Older cuDNN releases lack them.
            for name in ["cudnn_ext64_9.dll", "cudnn_engines_tensor_ir64_9.dll"] {
                if dir.join(name).is_file() {
                    ort::util::preload_dylib(dir.join(name))
                        .map_err(|e| ort::Error::new(e.to_string()))?;
                }
            }
            Ok(())
        }
        None => Ok(()),
    }
}

struct Features {
    points: Vec<f32>,
    normalized: Vec<f32>,
    desc: Vec<f32>,
}

impl Features {
    fn extract(net: &mut Session, frame: &TrackFrame) -> Option<Self> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        let (pw, ph) = (w.next_multiple_of(8), h.next_multiple_of(8));
        let mut data = vec![0f32; pw * ph];
        for (src, dst) in frame.luma.chunks_exact(w).zip(data.chunks_exact_mut(pw)) {
            for (v, &g) in dst.iter_mut().zip(src) {
                *v = g as f32 / 255.;
            }
        }
        let input = Tensor::from_array(([1, 1, ph, pw], data)).ok()?;
        let out = net.run(ort::inputs![input]).ok()?;
        let k = out.get("keypoints")?;
        let points = if let Ok((_, p)) = k.try_extract_tensor::<f32>() {
            p.to_vec()
        } else {
            k.try_extract_tensor::<i64>()
                .ok()?
                .1
                .iter()
                .map(|&v| v as f32)
                .collect()
        };
        let (shape, desc) = out.get("descriptors")?.try_extract_tensor::<f32>().ok()?;
        if points.is_empty()
            || points.len() % 2 != 0
            || shape.last() != Some(&256)
            || desc.len() != points.len() / 2 * 256
        {
            return None;
        }
        let normalized = points
            .chunks_exact(2)
            .flat_map(|p| {
                [
                    (2. * p[0] - pw as f32) / pw.max(ph) as f32,
                    (2. * p[1] - ph as f32) / pw.max(ph) as f32,
                ]
            })
            .collect();
        Some(Self {
            points,
            normalized,
            desc: desc.to_vec(),
        })
    }

    fn point(&self, i: i64) -> Option<(f64, f64)> {
        let offset = usize::try_from(i).ok()?.checked_mul(2)?;
        Some((
            *self.points.get(offset)? as f64,
            *self.points.get(offset + 1)? as f64,
        ))
    }
}

pub(super) struct Matcher {
    detector: Session,
    glue: Session,
    cache: VecDeque<(usize, Features)>,
}

impl Matcher {
    pub(super) fn new(dir: &Path) -> Option<Self> {
        Some(Self {
            detector: session(&dir.join("superpoint.onnx"))?,
            glue: session(&dir.join("lightglue_sp.onnx"))?,
            cache: VecDeque::new(),
        })
    }

    pub(super) fn matches(
        &mut self,
        src: usize,
        dst: usize,
        a: &TrackFrame,
        b: &TrackFrame,
    ) -> Option<Vec<super::Match>> {
        for (i, frame) in [(src, a), (dst, b)] {
            let entry = if let Some(pos) = self.cache.iter().position(|v| v.0 == i) {
                self.cache.remove(pos)?
            } else {
                (i, Features::extract(&mut self.detector, frame)?)
            };
            self.cache.push_front(entry);
            self.cache.truncate(16);
        }
        let (a, b) = (&self.cache.get(1)?.1, &self.cache.front()?.1);
        let tensor =
            |data: &[f32], d| Tensor::from_array(([1, data.len() / d, d], data.to_vec())).ok();
        let out = self
            .glue
            .run(ort::inputs![
                "kpts0"=>tensor(&a.normalized,2)?, "kpts1"=>tensor(&b.normalized,2)?,
                "desc0"=>tensor(&a.desc,256)?, "desc1"=>tensor(&b.desc,256)?
            ])
            .ok()?;
        let (dims, indices) = out.get("matches")?.try_extract_tensor::<i64>().ok()?;
        let columns = *dims.last()? as usize;
        if !matches!(columns, 2 | 3) {
            return None;
        }
        let scores = out
            .get("mscores")
            .or_else(|| out.get("scores"))?
            .try_extract_tensor::<f32>()
            .ok()?
            .1;
        Some(
            indices
                .chunks_exact(columns)
                .zip(scores)
                .filter_map(|(row, &s)| {
                    let (x, y) = a.point(row[columns - 2])?;
                    let (u, v) = b.point(row[columns - 1])?;
                    Some((x, y, u, v, s))
                })
                .collect(),
        )
    }
}

pub(crate) struct Matting(Session);
impl Matting {
    pub(crate) fn new(dir: &Path) -> Option<Self> {
        Some(Self(session(&dir.join("modnet.onnx"))?))
    }
    pub(crate) fn mask(&mut self, frame: &FrameBuffer) -> Option<ForegroundMask> {
        const SIDE: usize = 512;
        let mut data = vec![0f32; 3 * SIDE * SIDE];
        for y in 0..SIDE {
            for x in 0..SIDE {
                let w = frame.width as usize;
                let idx = (y * frame.height as usize / SIDE * w + x * w / SIDE) * 4;
                for c in 0..3 {
                    data[c * SIDE * SIDE + y * SIDE + x] = frame.data[idx + c] as f32 / 127.5 - 1.;
                }
            }
        }
        let input = Tensor::from_array(([1, 3, SIDE, SIDE], data)).ok()?;
        let out = self.0.run(ort::inputs![input]).ok()?;
        let value = out.values().next()?;
        let (_, mask) = value.try_extract_tensor::<f32>().ok()?;
        ForegroundMask::new(SIDE, SIDE, mask.to_vec())
    }
}

#[test]
fn an_unusable_runtime_is_an_error_rather_than_a_hang() {
    assert!(check_runtime(Path::new("nonexistent_runtime")).is_err());
    #[cfg(windows)]
    assert!(check_runtime(Path::new("kernel32.dll")).unwrap_err().contains("is not ONNX Runtime"));
}

#[test]
fn missing_weights_do_not_initialize_runtime() {
    let dir = std::path::Path::new("nonexistent_model_dir");
    assert!(Matcher::new(dir).is_none());
    assert!(Matting::new(dir).is_none());
}
