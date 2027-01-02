//! Dynamic ONNX inference for separate point detector, LightGlue and MODNet graphs.
//! The model file and tensor contracts are documented in README.md.
use crate::{
    engine::{
        options,
        pipeline::{FrameBuffer, TrackFrame},
    },
    panogif::ForegroundMask,
};
use ort::{
    ep::ExecutionProvider as _,
    memory::DeviceType,
    environment::Environment,
    session::{builder::SessionBuilder, Session, SessionOutputs},
    value::{Tensor, TensorRef},
};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::Instant,
};

static RUNTIME_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    /// A Qualcomm NPU, with a model that was compiled for it.
    Npu,
    Cuda,
    QnnHtp,
    QnnGpu,
    DirectMlGpu,
    DirectMlNpu,
    Cpu,
}

impl Backend {
    fn label(self) -> &'static str {
        match self {
            Backend::Npu => "NPU (Qualcomm)",
            Backend::Cuda => "CUDA",
            Backend::QnnHtp => "QNN (NPU)",
            Backend::QnnGpu => "QNN (GPU)",
            Backend::DirectMlGpu => "DirectML (GPU)",
            Backend::DirectMlNpu => "DirectML (NPU)",
            Backend::Cpu => "CPU",
        }
    }

    fn is_cpu(self) -> bool {
        self == Backend::Cpu
    }

    /// Whether a model is compiled again whenever the size of its input changes.
    /// That can take many times longer than running it.
    fn compiles_per_size(self) -> bool {
        !matches!(self, Backend::Npu | Backend::Cpu | Backend::Cuda)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceChoice {
    Auto,
    Cpu,
    Cuda,
    Gpu,
    Npu,
    QnnHtp,
    QnnGpu,
    DirectMlGpu,
    DirectMlNpu,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AvailableEps {
    cuda: bool,
    qnn: bool,
    directml: bool,
}

fn parse_device_choice(raw: Option<&str>) -> Result<DeviceChoice, String> {
    let Some(raw) = raw else {
        return Ok(DeviceChoice::Auto);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Ok(DeviceChoice::Auto),
        "cpu" => Ok(DeviceChoice::Cpu),
        "cuda" => Ok(DeviceChoice::Cuda),
        "gpu" => Ok(DeviceChoice::Gpu),
        "npu" => Ok(DeviceChoice::Npu),
        "qnn" | "qnn-htp" | "qnn-npu" => Ok(DeviceChoice::QnnHtp),
        "qnn-gpu" => Ok(DeviceChoice::QnnGpu),
        "directml" | "dml" | "directml-gpu" | "dml-gpu" => Ok(DeviceChoice::DirectMlGpu),
        "directml-npu" | "dml-npu" => Ok(DeviceChoice::DirectMlNpu),
        other => Err(format!(
            "Unknown RESTFRAME_ML_DEVICE={other:?} (expected auto, cpu, cuda, gpu, npu, qnn, qnn-gpu, directml, directml-npu); using auto"
        )),
    }
}

fn available_eps() -> AvailableEps {
    AvailableEps {
        cuda: ort::ep::CUDA::default().is_available().unwrap_or(false),
        qnn: ort::ep::QNN::default().is_available().unwrap_or(false),
        directml: ort::ep::DirectML::default().is_available().unwrap_or(false),
    }
}

fn plan_backends(choice: DeviceChoice, avail: AvailableEps) -> Vec<Backend> {
    let mut plan = Vec::new();
    match choice {
        DeviceChoice::Cpu => {}
        DeviceChoice::Auto => {
            if avail.cuda {
                plan.push(Backend::Cuda);
            }
            if avail.qnn {
                // Prefer the Hexagon NPU, then fall back to Adreno GPU if HTP rejects a graph.
                plan.push(Backend::QnnHtp);
                plan.push(Backend::QnnGpu);
            }
            if avail.directml {
                plan.push(Backend::DirectMlGpu);
            }
        }
        DeviceChoice::Gpu => {
            if avail.cuda {
                plan.push(Backend::Cuda);
            }
            if avail.directml {
                plan.push(Backend::DirectMlGpu);
            }
            if avail.qnn {
                plan.push(Backend::QnnGpu);
            }
        }
        DeviceChoice::Npu => {
            if avail.qnn {
                plan.push(Backend::QnnHtp);
            }
            if avail.directml {
                plan.push(Backend::DirectMlNpu);
            }
        }
        DeviceChoice::Cuda => plan.push(Backend::Cuda),
        DeviceChoice::QnnHtp => plan.push(Backend::QnnHtp),
        DeviceChoice::QnnGpu => plan.push(Backend::QnnGpu),
        DeviceChoice::DirectMlGpu => plan.push(Backend::DirectMlGpu),
        DeviceChoice::DirectMlNpu => plan.push(Backend::DirectMlNpu),
    }
    plan.push(Backend::Cpu);
    plan
}

fn runtime_dir() -> Option<&'static Path> {
    RUNTIME_DIR.get().and_then(Option::as_deref)
}

/// Why ONNX Runtime does not work, or nothing if it does. Only looked for once,
/// until [`retry_runtime`].
static RUNTIME: Mutex<Option<Result<(), String>>> = Mutex::new(None);

/// Whether ONNX Runtime loads.
pub(crate) fn runtime_ready() -> bool {
    runtime_error().is_none()
}

pub(crate) fn runtime_error() -> Option<String> {
    let mut state = RUNTIME.lock().unwrap_or_else(|broken| broken.into_inner());
    state.get_or_insert_with(load_runtime).clone().err()
}

/// Look for ONNX Runtime again, after it was installed.
pub(crate) fn retry_runtime() {
    let mut state = RUNTIME.lock().unwrap_or_else(|broken| broken.into_inner());
    if matches!(*state, Some(Err(_))) {
        *state = None;
    }
}

/// Where ONNX Runtime may be, best first.
fn runtime_candidates() -> Vec<PathBuf> {
    let name = libloading::library_filename("onnxruntime");
    let beside = |file: &Path| Some(std::env::current_exe().ok()?.parent()?.join(file)).filter(|path| path.is_file());
    let mut found = Vec::new();
    if let Some(chosen) = std::env::var_os("ORT_DYLIB_PATH").filter(|path| !path.is_empty()).map(PathBuf::from) {
        found.push(beside(&chosen).unwrap_or(chosen));
    }
    found.extend(beside(Path::new(&name)));
    found.extend(crate::engine::downloads::runtime_library());
    if cfg!(windows) {
        // Windows has an old copy of its own. Loading that one could tie a newer
        // one to the old DirectML beside it.
        let windows = std::env::var_os("SystemRoot").map(PathBuf::from);
        let path = std::env::var_os("PATH").unwrap_or_default();
        found.extend(std::env::split_paths(&path)
            .filter(|folder| !windows.as_ref().is_some_and(|windows| is_inside(folder, windows)))
            .map(|folder| folder.join(&name))
            .filter(|path| path.is_absolute() && path.is_file()));
    } else {
        found.push(name.into());
    }
    found
}

/// Whether a Windows folder is in another. Upper and lower case are the same.
fn is_inside(folder: &Path, parent: &Path) -> bool {
    let lower = |path: &Path| PathBuf::from(path.to_string_lossy().to_lowercase());
    lower(folder).starts_with(lower(parent))
}

fn load_runtime() -> Result<(), String> {
    let mut problem = None;
    for lib in runtime_candidates() {
        let dir = lib.parent().filter(|p| !p.as_os_str().is_empty()).map(Path::to_path_buf);
        #[cfg(windows)]
        if let Some(dir) = &dir {
            // Bind Microsoft.ML.OnnxRuntime.DirectML to the bundled DirectML.dll
            // rather than whatever version sits in System32.
            let dml = dir.join("DirectML.dll");
            if dml.is_file() {
                let _ = ort::util::preload_dylib(dml);
            }
        }
        // Explicit initialization is fallible, unlike implicit runtime loading.
        match check_runtime(&lib).and_then(|()| ort::init_from(&lib).map_err(|e| e.to_string())) {
            Ok(env) => {
                env.commit();
                let _ = RUNTIME_DIR.set(dir);
                return Ok(());
            }
            Err(reason) => problem = problem.or(Some(reason)),
        }
    }
    Err(problem.unwrap_or_else(|| "it is not installed".into()))
}

/// Whether `ort` will accept this library.
///
/// `ort` creates its errors through the runtime, so reporting that the runtime
/// did not load tries to load it again and hangs.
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

fn device_choice() -> DeviceChoice {
    static WARNED: OnceLock<()> = OnceLock::new();
    let raw = std::env::var("RESTFRAME_ML_DEVICE").ok();
    match parse_device_choice(raw.as_deref()) {
        Ok(choice) => choice,
        Err(msg) => {
            WARNED.get_or_init(|| eprintln!("{msg}"));
            DeviceChoice::Auto
        }
    }
}

/// Sizes that an input keeps, by the name the model gives them. Names that a
/// model does not have are ignored.
type Sizes = Vec<(&'static str, usize)>;

/// Models that were timed on the CPU and on a graphics processor, and whether
/// the CPU was faster.
static CPU_IS_FASTER: Mutex<Vec<(PathBuf, bool)>> = Mutex::new(Vec::new());

fn cpu_is_faster(path: &Path) -> Option<bool> {
    let known = CPU_IS_FASTER.lock().unwrap_or_else(|broken| broken.into_inner());
    known.iter().find(|(model, _)| model == path).map(|&(_, faster)| faster)
}

/// How long a model takes on the device it was given, in milliseconds.
#[derive(Default)]
struct Pace {
    runs: u32,
    best: f64,
}

impl Pace {
    /// Runs that are timed. The first one also compiles the model.
    const RUNS: u32 = 3;
    /// A device this quick is not worth comparing.
    const QUICK: f64 = 30.0;

    /// Add a run. Returns whether the device is slow enough to try the CPU.
    fn is_slow(&mut self, started: Instant) -> bool {
        let took = started.elapsed().as_secs_f64() * 1e3;
        self.runs = self.runs.saturating_add(1);
        if self.runs == 1 || self.runs > Self::RUNS {
            return false;
        }
        self.best = if self.runs == 2 { took } else { self.best.min(took) };
        self.runs == Self::RUNS && self.best > Self::QUICK
    }
}

/// A model, and where it runs.
struct Model {
    session: Session,
    backend: Backend,
    path: PathBuf,
    sizes: Sizes,
    pace: Pace,
}

impl Model {
    /// `sizes` only binds devices for which [`Backend::compiles_per_size`] holds.
    fn new(path: PathBuf, sizes: Sizes) -> Option<Self> {
        let (session, backend) = session(&path, &sizes, None)?;
        Some(Self { session, backend, path, sizes, pace: Pace::default() })
    }

    /// Run the model once. Some drivers accept a model and then fail to run it, so
    /// a failure moves the model to the next device for good.
    fn run<T>(&mut self, infer: impl Fn(&mut Session) -> ort::Result<T>) -> Option<T> {
        loop {
            let started = Instant::now();
            let error = match infer(&mut self.session) {
                Ok(result) => {
                    if self.pace.is_slow(started) {
                        self.try_cpu(&infer);
                    }
                    return Some(result);
                }
                Err(error) => error,
            };
            let name = self.path.display();
            if self.backend.is_cpu() {
                eprintln!("Could not run {name} ({error})");
                return None;
            }
            eprintln!("{} could not run {name} ({error})", self.backend.label());
            (self.session, self.backend) = session(&self.path, &self.sizes, Some(self.backend))?;
            self.pace = Pace::default();
        }
    }

    /// Move to the CPU if the same work is clearly faster there. Some graphics
    /// processors, mostly in tablets, are several times slower with some models.
    fn try_cpu<T>(&mut self, infer: impl Fn(&mut Session) -> ort::Result<T>) {
        let compared = matches!(self.backend, Backend::DirectMlGpu | Backend::QnnGpu | Backend::QnnHtp);
        if !compared || device_choice() != DeviceChoice::Auto || cpu_is_faster(&self.path).is_some() {
            return;
        }
        let Ok(mut cpu) = open(&self.path, &self.sizes, Backend::Cpu) else { return };
        let mut best = f64::INFINITY;
        for _ in 0..2 {
            let started = Instant::now();
            if infer(&mut cpu).is_err() {
                return;
            }
            best = best.min(started.elapsed().as_secs_f64() * 1e3);
        }
        // A close call stays where it is, and leaves the CPU to other work.
        let faster = best < 0.8 * self.pace.best;
        CPU_IS_FASTER.lock().unwrap_or_else(|broken| broken.into_inner()).push((self.path.clone(), faster));
        if faster {
            let name = self.path.file_stem().unwrap_or_default().to_string_lossy();
            eprintln!("Running {name} on CPU, which is faster here ({best:.0} ms) than {} ({:.0} ms).", self.backend.label(), self.pace.best);
            (self.session, self.backend) = (cpu, Backend::Cpu);
        }
    }
}

/// Files for a Qualcomm NPU, in `npu` beside the models: its add-on for ONNX
/// Runtime, and models compiled for the chip under their usual names.
const NPU_ADD_ON: &str = "onnxruntime_providers_qnn.dll";
const NPU_PROVIDER: &str = "QNNExecutionProvider";

/// The compiled copy of a model, if it is there with the add-on.
fn npu_copy(model: &Path) -> Option<PathBuf> {
    let folder = model.parent()?.join("npu");
    let copy = folder.join(model.file_name()?);
    (copy.is_file() && folder.join(NPU_ADD_ON).is_file()).then_some(copy)
}

fn add_npu(builder: SessionBuilder, folder: &Path) -> ort::Result<SessionBuilder> {
    let env = Environment::current()?;
    static ADDED: OnceLock<Result<(), String>> = OnceLock::new();
    ADDED
        .get_or_init(|| env.register_ep_library(NPU_PROVIDER, folder.join(NPU_ADD_ON)).map(drop).map_err(|e| e.to_string()))
        .clone()
        .map_err(ort::Error::new)?;
    let devices: Vec<_> = env.devices()
        .filter(|device| device.ty() == DeviceType::NPU && device.ep().is_ok_and(|name| name == NPU_PROVIDER))
        .collect();
    if devices.is_empty() {
        let found: Vec<_> = env.devices()
            .map(|device| format!("{} {:?}", device.ep().unwrap_or("unknown"), device.ty()))
            .collect();
        return Err(ort::Error::new(format!("there is no supported NPU, only: {}", found.join(", "))));
    }
    let option = |key: &str, value: String| (format!("{NPU_PROVIDER}.{key}"), value);
    let options = [
        option("backend_path", folder.join("QnnHtp.dll").to_string_lossy().into_owned()),
        option("htp_performance_mode", "burst".into()),
    ];
    Ok(builder
        .with_config_entry("session.disable_cpu_ep_fallback", "1")?
        .with_devices(devices, Some(&options))?)
}

/// Open a model on the best device, or on the best one after `failed`.
fn session(path: &Path, sizes: &Sizes, failed: Option<Backend>) -> Option<(Session, Backend)> {
    if !path.is_file() || !runtime_ready() {
        return None;
    }
    let choice = device_choice();
    let mut backends = plan_backends(choice, available_eps());
    if matches!(choice, DeviceChoice::Auto | DeviceChoice::Npu | DeviceChoice::QnnHtp) && npu_copy(path).is_some() {
        backends.insert(0, Backend::Npu);
    }
    if choice == DeviceChoice::Auto && cpu_is_faster(path) == Some(true) {
        backends = vec![Backend::Cpu];
    }
    if let Some(failed) = failed {
        let next = backends.iter().position(|&backend| backend == failed).map_or(backends.len() - 1, |at| at + 1);
        backends.drain(..next);
    }
    if matches!(choice, DeviceChoice::Gpu | DeviceChoice::Npu) && backends == [Backend::Cpu] {
        eprintln!(
            "No compatible {} execution provider in loaded ONNX Runtime; running {} on CPU",
            if choice == DeviceChoice::Npu { "NPU" } else { "GPU" },
            path.display()
        );
    }
    for backend in backends {
        match open(path, sizes, backend) {
            Ok(session) => {
                let name = path.file_stem().unwrap_or_default().to_string_lossy();
                eprintln!("Running {name} on {}.", backend.label());
                return Some((session, backend));
            }
            Err(e) if !backend.is_cpu() => {
                eprintln!("{} unavailable for {} ({e})", backend.label(), path.display());
            }
            Err(e) => {
                eprintln!("Could not open {} ({e})", path.display());
                return None;
            }
        }
    }
    None
}

fn open(path: &Path, sizes: &Sizes, backend: Backend) -> ort::Result<Session> {
    // The user's core count is for CPU inference. Hardware EPs have their own default.
    let chosen = if backend.is_cpu() {
        options::chosen_ml_cores()
    } else {
        None
    };
    let threads = chosen
        .or_else(|| std::env::var("RESTFRAME_ML_THREADS").ok()?.parse().ok())
        .unwrap_or_else(|| {
            if backend.is_cpu() {
                options::default_ml_cores(options::physical_cores())
            } else {
                2
            }
        });
    let mut builder = Session::builder()?.with_intra_threads(threads)?;
    let compiled = npu_copy(path).filter(|_| backend == Backend::Npu);
    builder = match backend {
        Backend::Cpu => builder,
        Backend::Npu => {
            let folder = compiled.as_deref().and_then(Path::parent)
                .ok_or_else(|| ort::Error::new("there is no copy for the NPU"))?;
            add_npu(builder, folder)?
        }
        Backend::Cuda => {
            preload_cudnn()?;
            builder.with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])?
        }
        Backend::QnnHtp => {
            preload_qnn(&["QnnSystem.dll", "QnnHtpPrepare.dll"])?;
            builder.with_execution_providers([ort::ep::QNN::default()
                .with_backend_path(qnn_backend_path("QnnHtp.dll"))
                .with_htp_fp16_precision(true)
                .with_performance_mode(ort::ep::qnn::PerformanceMode::HighPerformance)
                .build()
                .error_on_failure()])?
        }
        Backend::QnnGpu => {
            preload_qnn(&["QnnSystem.dll"])?;
            builder.with_execution_providers([ort::ep::QNN::default()
                .with_backend_path(qnn_backend_path("QnnGpu.dll"))
                .build()
                .error_on_failure()])?
        }
        Backend::DirectMlGpu | Backend::DirectMlNpu => {
            preload_directml()?;
            let filter = if backend == Backend::DirectMlNpu {
                ort::ep::directml::DeviceFilter::Npu
            } else {
                ort::ep::directml::DeviceFilter::Gpu
            };
            // DirectML requires sequential execution and disabled memory pattern optimization.
            builder
                .with_parallel_execution(false)?
                .with_memory_pattern(false)?
                .with_execution_providers([ort::ep::DirectML::default()
                    .with_device_filter(filter)
                    .with_performance_preference(
                        ort::ep::directml::PerformancePreference::HighPerformance,
                    )
                    .build()
                    .error_on_failure()])?
        }
    };
    if backend.compiles_per_size() {
        for &(name, size) in sizes {
            builder = builder.with_dimension_override(name, size as i64)?;
        }
    }
    builder.commit_from_file(compiled.as_deref().unwrap_or(path))
}

/// Print how fast the models run on each device, and whether the results agree.
/// Each line is printed as soon as it is known, in case a driver crashes.
pub fn check() {
    check_tracking();
    check_masks();
}

pub(crate) struct TrackingBench {
    pub model: &'static str,
    pub backend: &'static str,
    pub is_cpu: bool,
    pub detect_ms: f64,
    pub match_ms: f64,
    pub matches: usize,
    pub open_ms: f64,
}

pub(crate) struct MaskBench {
    pub backend: &'static str,
    pub is_cpu: bool,
    pub mask_ms: f64,
    pub open_ms: f64,
}

pub(crate) struct MlBench {
    pub runtime_error: Option<String>,
    pub models_dir: Option<PathBuf>,
    pub tracking: Option<Result<TrackingBench, String>>,
    pub masking: Option<Result<MaskBench, String>>,
    pub notes: Vec<String>,
}

/// Time the installed ML models on the best working backend for the system benchmark.
/// Never downloads anything and respects `cancel` between inferences.
pub(crate) fn benchmark(cancel: &std::sync::atomic::AtomicBool) -> MlBench {
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    let mut out = MlBench {
        runtime_error: runtime_error(),
        models_dir: options::models_dir(),
        tracking: None,
        masking: None,
        notes: Vec::new(),
    };
    if out.runtime_error.is_some() {
        return out;
    }
    let Some(dir) = out.models_dir.clone() else {
        return out;
    };

    let choice = device_choice();
    let base_backends = plan_backends(choice, available_eps());

    if let Some(kind) = Detector::installed(&dir) {
        let mut last_err = None;
        for &backend in &base_backends {
            if cancel.load(Ordering::Relaxed) {
                last_err = Some("cancelled".to_string());
                break;
            }
            match Matcher::time_budgeted(&dir, kind, backend, Duration::from_secs_f64(2.5), cancel) {
                Ok(res) => {
                    out.tracking = Some(Ok(res));
                    last_err = None;
                    break;
                }
                Err(err) => {
                    if !backend.is_cpu() {
                        out.notes.push(format!(
                            "{} tracking unavailable on {}: {err}",
                            kind.file,
                            backend.label()
                        ));
                    }
                    last_err = Some(err);
                }
            }
        }
        if out.tracking.is_none() {
            if let Some(err) = last_err {
                out.tracking = Some(Err(err));
            }
        }
    }

    let mask_path = dir.join("modnet.onnx");
    if mask_path.is_file() && !cancel.load(Ordering::Relaxed) {
        let mut backends = base_backends;
        if matches!(choice, DeviceChoice::Auto | DeviceChoice::Npu | DeviceChoice::QnnHtp)
            && npu_copy(&mask_path).is_some()
        {
            backends.insert(0, Backend::Npu);
        }
        const SIDE: usize = MASK_SIDE;
        let data: Vec<f32> = (0..3 * SIDE * SIDE)
            .map(|i| {
                let (x, y) = (
                    (i % SIDE) as f32 / SIDE as f32 - 0.5,
                    (i / SIDE % SIDE) as f32 / SIDE as f32 - 0.5,
                );
                let head = x * x + (y + 0.15) * (y + 0.15) < 0.015;
                let body = y > 0.0 && x.abs() < 0.1 + 0.3 * y;
                if head || body {
                    0.6 - 0.3 * (i / SIDE / SIDE) as f32
                } else {
                    -0.5 + 0.3 * y
                }
            })
            .collect();
        let run_once = |net: &mut Session| -> ort::Result<()> {
            let input = TensorRef::from_array_view(([1, 3, SIDE, SIDE], &*data))?;
            let out = net.run(ort::inputs![input])?;
            let _ = out[0].try_extract_tensor::<f32>()?;
            Ok(())
        };
        let mut last_err = None;
        for backend in backends {
            if cancel.load(Ordering::Relaxed) {
                last_err = Some("cancelled".to_string());
                break;
            }
            let started = Instant::now();
            let attempt = open(&mask_path, &mask_sizes(), backend).and_then(|mut net| {
                run_once(&mut net)?;
                let open_ms = started.elapsed().as_secs_f64() * 1e3;
                let loop_start = Instant::now();
                let mut runs = 0usize;
                let budget = Duration::from_secs_f64(2.0);
                while runs < 30 {
                    if runs >= 3 && (cancel.load(Ordering::Relaxed) || loop_start.elapsed() >= budget) {
                        break;
                    }
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    run_once(&mut net)?;
                    runs += 1;
                }
                if runs == 0 {
                    return Err(ort::Error::new("cancelled"));
                }
                let mask_ms = loop_start.elapsed().as_secs_f64() * 1e3 / runs as f64;
                Ok(MaskBench {
                    backend: backend.label(),
                    is_cpu: backend.is_cpu(),
                    mask_ms,
                    open_ms,
                })
            });
            match attempt {
                Ok(res) => {
                    out.masking = Some(Ok(res));
                    last_err = None;
                    break;
                }
                Err(err) => {
                    let msg = err.to_string();
                    if !backend.is_cpu() {
                        out.notes.push(format!(
                            "modnet.onnx unavailable on {}: {msg}",
                            backend.label()
                        ));
                    }
                    last_err = Some(msg);
                }
            }
        }
        if out.masking.is_none() {
            if let Some(err) = last_err {
                out.masking = Some(Err(err));
            }
        }
    }

    out
}

fn check_tracking() {
    let installed = options::models_dir().and_then(|dir| Some((Detector::installed(&dir)?, dir)));
    let Some((kind, dir)) = installed else {
        return println!("There are no tracking models to check with.");
    };
    if let Some(reason) = runtime_error() {
        return println!("ONNX Runtime does not work: {reason}.");
    }
    println!("Tracking with {}", kind.file);
    let mut backends = plan_backends(DeviceChoice::Auto, available_eps());
    backends.rotate_right(1); // the CPU, which cannot crash a driver
    for backend in backends {
        print!("{:<16}", backend.label());
        let _ = std::io::Write::flush(&mut std::io::stdout());
        match Matcher::time(&dir, kind, backend) {
            Ok((find, pair, found)) => println!("{find:6.1} ms to find points in a frame, {pair:6.1} ms to match two frames ({found} matches)"),
            Err(error) => println!("does not work: {error}"),
        }
    }
    println!("\nMasks");
}

fn check_masks() {
    let Some(path) = options::models_dir().map(|dir| dir.join("modnet.onnx")).filter(|path| path.is_file()) else {
        return println!("There is no modnet.onnx to check with.");
    };
    if !runtime_ready() {
        return println!("ONNX Runtime did not load.");
    }
    const SIDE: usize = MASK_SIDE;
    let data: Vec<f32> = (0..3 * SIDE * SIDE).map(|i| {
        let (x, y) = ((i % SIDE) as f32 / SIDE as f32 - 0.5, (i / SIDE % SIDE) as f32 / SIDE as f32 - 0.5);
        let head = x * x + (y + 0.15) * (y + 0.15) < 0.015;
        let body = y > 0.0 && x.abs() < 0.1 + 0.3 * y;
        if head || body { 0.6 - 0.3 * (i / SIDE / SIDE) as f32 } else { -0.5 + 0.3 * y }
    }).collect();
    let run = |net: &mut Session| -> ort::Result<Vec<f32>> {
        let input = TensorRef::from_array_view(([1, 3, SIDE, SIDE], &*data))?;
        let out = net.run(ort::inputs![input])?;
        Ok(out[0].try_extract_tensor::<f32>()?.1.to_vec())
    };
    let mut backends = vec![Backend::Cpu];
    backends.extend(plan_backends(DeviceChoice::Auto, available_eps()).into_iter().filter(|backend| !backend.is_cpu()));
    if npu_copy(&path).is_some() {
        backends.push(Backend::Npu);
    } else {
        println!("The NPU files are not installed.");
    }
    let mut expected = None;
    for backend in backends {
        print!("{:<16}", backend.label());
        let _ = std::io::Write::flush(&mut std::io::stdout());
        let started = Instant::now();
        let result = open(&path, &mask_sizes(), backend).and_then(|mut net| {
            let opened = started.elapsed();
            let mask = run(&mut net)?;
            let first = started.elapsed() - opened;
            let started = Instant::now();
            for _ in 0..10 {
                run(&mut net)?;
            }
            Ok((mask, opened, first, started.elapsed() / 10))
        });
        match result {
            Ok((mask, opened, first, each)) => {
                let expected = expected.get_or_insert_with(|| mask.clone());
                let differ = mask.iter().zip(&*expected).filter(|(a, b)| (**a > 0.5) != (**b > 0.5)).count();
                println!(
                    "{:6.1} ms per mask, {:5.0} ms to open, {:5.0} ms for the first. {:.2}% of the mask differs from the CPU",
                    each.as_secs_f64() * 1e3, opened.as_secs_f64() * 1e3, first.as_secs_f64() * 1e3,
                    differ as f64 * 100.0 / mask.len() as f64,
                );
            }
            Err(error) => println!("does not work: {error}"),
        }
    }
}

fn runtime_or_env_dir() -> Option<PathBuf> {
    runtime_dir().map(Path::to_path_buf).or_else(|| {
        let lib = std::env::var_os("ORT_DYLIB_PATH")?;
        Some(Path::new(&lib).parent()?.to_path_buf())
    })
}

fn qnn_backend_path(dll: &str) -> String {
    runtime_dir()
        .map(|dir| dir.join(dll))
        .filter(|path| path.is_file())
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|| dll.to_string())
}

/// ONNX Runtime loads cuDNN by bare name, on first inference. Without this a
/// session opens fine, then every convolution fails.
fn preload_cudnn() -> ort::Result<()> {
    if !cfg!(windows) {
        return Ok(());
    }
    static DONE: OnceLock<Result<(), String>> = OnceLock::new();
    let result = DONE.get_or_init(|| {
        let dir = runtime_or_env_dir().filter(|dir| dir.join("cudnn64_9.dll").is_file());
        // Without a copy beside the runtime, leave it to the system search path.
        let Some(dir) = dir else {
            return Ok(());
        };
        ort::ep::cuda::preload_dylibs(None, Some(&dir)).map_err(|e| e.to_string())?;
        // Added after ort's list was written. Older cuDNN releases lack them.
        for name in ["cudnn_ext64_9.dll", "cudnn_engines_tensor_ir64_9.dll"] {
            if dir.join(name).is_file() {
                ort::util::preload_dylib(dir.join(name)).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    });
    result.clone().map_err(ort::Error::new)
}

fn preload_qnn(dlls: &[&str]) -> ort::Result<()> {
    if !cfg!(windows) {
        return Ok(());
    }
    static SYSTEM_DONE: OnceLock<Result<(), String>> = OnceLock::new();
    static HTP_PREPARE_DONE: OnceLock<Result<(), String>> = OnceLock::new();
    let Some(dir) = runtime_dir() else {
        return Ok(());
    };
    for &name in dlls {
        let lock = match name {
            "QnnSystem.dll" => &SYSTEM_DONE,
            "QnnHtpPrepare.dll" => &HTP_PREPARE_DONE,
            _ => {
                let path = dir.join(name);
                if path.is_file() {
                    ort::util::preload_dylib(path)
                        .map_err(|e| ort::Error::new(e.to_string()))?;
                }
                continue;
            }
        };
        let result = lock.get_or_init(|| {
            let path = dir.join(name);
            if path.is_file() {
                ort::util::preload_dylib(path).map_err(|e| e.to_string())?;
            }
            Ok(())
        });
        result.clone().map_err(ort::Error::new)?;
    }
    Ok(())
}

fn preload_directml() -> ort::Result<()> {
    if !cfg!(windows) {
        return Ok(());
    }
    static DONE: OnceLock<Result<(), String>> = OnceLock::new();
    let result = DONE.get_or_init(|| {
        let Some(dir) = runtime_dir() else {
            return Ok(());
        };
        let path = dir.join("DirectML.dll");
        if path.is_file() {
            ort::util::preload_dylib(path).map_err(|e| e.to_string())?;
        }
        Ok(())
    });
    result.clone().map_err(ort::Error::new)
}

/// A point detector with the LightGlue model that was trained for it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Detector {
    file: &'static str,
    matcher: &'static str,
    /// Color channels it reads. Frames are gray, so all get the same values.
    channels: usize,
    /// The sides of its input are multiples of this.
    step: usize,
    /// Numbers that describe a point.
    numbers: usize,
    /// Most points kept in a frame. The matcher's work grows with the square of this.
    points: usize,
}

/// The first one that is installed is used.
const DETECTORS: [Detector; 2] = [
    Detector { file: "superpoint.onnx", matcher: "lightglue_sp.onnx", channels: 1, step: 8, numbers: 256, points: 512 },
    Detector { file: "disk.onnx", matcher: "lightglue_disk.onnx", channels: 3, step: 16, numbers: 128, points: 1024 },
];

impl Detector {
    pub(crate) fn installed(dir: &Path) -> Option<&'static Self> {
        DETECTORS.iter().find(|kind| dir.join(kind.file).is_file() && dir.join(kind.matcher).is_file())
    }
}

struct Features {
    points: Vec<f32>,
    normalized: Vec<f32>,
    desc: Vec<f32>,
}

impl Features {
    fn extract(net: &mut Model, kind: &Detector, frame: &TrackFrame) -> Option<Self> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        let (pw, ph) = (w.next_multiple_of(kind.step), h.next_multiple_of(kind.step));
        let mut data = vec![0f32; pw * ph];
        for (src, dst) in frame.luma.chunks_exact(w).zip(data.chunks_exact_mut(pw)) {
            for (v, &g) in dst.iter_mut().zip(src) {
                *v = g as f32 / 255.;
            }
        }
        let data = data.repeat(kind.channels);
        net.run(|net| {
            let input = TensorRef::from_array_view(([1, kind.channels, ph, pw], &*data))?;
            Ok(Self::read(&net.run(ort::inputs![input])?, kind, pw, ph))
        })?
    }

    fn read(out: &SessionOutputs, kind: &Detector, pw: usize, ph: usize) -> Option<Self> {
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
        let scores = out.get("scores").and_then(|v| Some(v.try_extract_tensor::<f32>().ok()?.1));
        if points.is_empty()
            || points.len() % 2 != 0
            || shape.last() != Some(&(kind.numbers as i64))
            || desc.len() != points.len() / 2 * kind.numbers
        {
            return None;
        }
        let (points, desc) = strongest(points, desc, kind, scores);
        let normalized = points
            .as_chunks::<2>()
            .0
            .iter()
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
            desc,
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

/// The best points and their descriptors, in their original order.
fn strongest(points: Vec<f32>, desc: &[f32], kind: &Detector, scores: Option<&[f32]>) -> (Vec<f32>, Vec<f32>) {
    let (count, most, numbers) = (points.len() / 2, kind.points, kind.numbers);
    if count <= most {
        return (points, desc.to_vec());
    }
    let mut order: Vec<_> = (0..count).collect();
    if let Some(scores) = scores.filter(|scores| scores.len() == count) {
        order.select_nth_unstable_by(most, |&a, &b| scores[b].total_cmp(&scores[a]));
        order.truncate(most);
        order.sort_unstable();
    } else {
        // Without scores, thin them out evenly.
        order = (0..most).map(|k| k * count / most).collect();
    }
    (
        order.iter().flat_map(|&i| &points[2 * i..][..2]).copied().collect(),
        order.iter().flat_map(|&i| &desc[numbers * i..][..numbers]).copied().collect(),
    )
}

/// One row per point. `pad` adds rows up to that many, for devices that need a
/// fixed size. They are blank points in a far corner of the frame, where they
/// hardly affect the others. Blank points in the middle do.
fn rows(data: &[f32], width: usize, pad: Option<usize>) -> ort::Result<Tensor<f32>> {
    let mut data = data.to_vec();
    if let Some(points) = pad {
        let blank = if width == 2 { 1.0 } else { 0.0 };
        data.resize(data.len().max(points * width), blank);
    }
    Tensor::from_array(([1, data.len() / width, width], data))
}

/// Pictures whose points are kept, at half a megabyte each. Enough to still have
/// the key frames of a typical clip when looking for revisits.
const CACHED: usize = 192;

/// A frame, and how much it was enlarged.
type Picture = (usize, f64);

pub(super) struct Matcher {
    kind: &'static Detector,
    detector: Model,
    glue: Model,
    cache: VecDeque<(Picture, Features)>,
}

impl Matcher {
    /// `frame` has the size of the frames to come, if they are all alike.
    pub(super) fn new(dir: &Path, frame: Option<(usize, usize)>) -> Option<Self> {
        let kind = Detector::installed(dir)?;
        let [detector, glue] = Self::models(dir, kind, frame);
        Some(Self {
            kind,
            detector: Model::new(detector.0, detector.1)?,
            glue: Model::new(glue.0, glue.1)?,
            cache: VecDeque::new(),
        })
    }

    fn models(dir: &Path, kind: &Detector, frame: Option<(usize, usize)>) -> [(PathBuf, Sizes); 2] {
        let size = frame.map(|(w, h)| vec![("width", w.next_multiple_of(kind.step)), ("height", h.next_multiple_of(kind.step))]);
        let count = vec![("num_keypoints0", kind.points), ("num_keypoints1", kind.points)];
        [
            (dir.join(kind.file), size.unwrap_or_default()),
            (dir.join(kind.matcher), count),
        ]
    }

    /// Time finding points and matching them on one device, in milliseconds,
    /// and count the matches.
    fn time(dir: &Path, kind: &'static Detector, backend: Backend) -> Result<(f64, f64, usize), String> {
        const SIZE: (usize, usize) = (360, 480);
        const FRAMES: usize = 6;
        // Blocks of random brightness, which slide a little from frame to frame.
        let frames: Vec<_> = (0..FRAMES).map(|n| TrackFrame {
            width: SIZE.0 as u32,
            height: SIZE.1 as u32,
            luma: (0..SIZE.0 * SIZE.1).map(|i| {
                let (x, y) = ((i % SIZE.0 + 3 * n) / 12, i / SIZE.0 / 12);
                ((x * 7919 + y * 104_729).wrapping_mul(2_654_435_761) >> 13) as u8
            }).collect(),
            scale: 1.0,
        }).collect();
        let [detector, glue] = Self::models(dir, kind, Some(SIZE)).map(|(path, sizes)| {
            open(&path, &sizes, backend).map(|session| {
                // Nothing may change the device while it is being timed.
                Model { session, backend, path, sizes, pace: Pace { runs: Pace::RUNS, best: 0.0 } }
            })
        });
        let error = |e: ort::Error| e.to_string();
        let mut matcher = Self { kind, detector: detector.map_err(error)?, glue: glue.map_err(error)?, cache: VecDeque::new() };
        let mut run = |a: usize, b: usize| {
            let started = Instant::now();
            let found = matcher.matches((a, 1.0), (b, 1.0), &frames[a], &frames[b]).map(|found| found.len());
            let moved = matcher.detector.backend != backend || matcher.glue.backend != backend;
            match found {
                Some(found) if !moved => Ok((started.elapsed().as_secs_f64() * 1e3, found)),
                _ => Err("it could not run".to_string()),
            }
        };
        // The first runs also compile the models.
        run(0, 1)?;
        // Each pair needs the points of one more frame, and then none.
        let (mut find, mut pair, mut found) = (0.0, 0.0, 0);
        for b in 2..FRAMES {
            let first = run(b - 1, b)?;
            let again = run(b - 1, b)?;
            find += first.0 - again.0;
            pair += again.0;
            found += again.1;
        }
        let count = (FRAMES - 2) as f64;
        Ok((find / count, pair / count, found / (FRAMES - 2)))
    }

    fn time_budgeted(
        dir: &Path,
        kind: &'static Detector,
        backend: Backend,
        budget: std::time::Duration,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<TrackingBench, String> {
        use std::sync::atomic::Ordering;

        const SIZE: (usize, usize) = (360, 480);
        const FRAMES: usize = 12;
        let frames: Vec<_> = (0..FRAMES)
            .map(|n| TrackFrame {
                width: SIZE.0 as u32,
                height: SIZE.1 as u32,
                luma: (0..SIZE.0 * SIZE.1)
                    .map(|i| {
                        let (x, y) = ((i % SIZE.0 + 3 * n) / 12, i / SIZE.0 / 12);
                        ((x * 7919 + y * 104_729).wrapping_mul(2_654_435_761) >> 13) as u8
                    })
                    .collect(),
                scale: 1.0,
            })
            .collect();
        let open_start = Instant::now();
        let [detector, glue] = Self::models(dir, kind, Some(SIZE)).map(|(path, sizes)| {
            open(&path, &sizes, backend).map(|session| Model {
                session,
                backend,
                path,
                sizes,
                pace: Pace {
                    runs: Pace::RUNS,
                    best: 0.0,
                },
            })
        });
        let error = |e: ort::Error| e.to_string();
        let mut matcher = Self {
            kind,
            detector: detector.map_err(error)?,
            glue: glue.map_err(error)?,
            cache: VecDeque::new(),
        };
        let open_ms = open_start.elapsed().as_secs_f64() * 1e3;
        let mut run = |a: usize, b: usize| {
            let started = Instant::now();
            let found = matcher
                .matches((a, 1.0), (b, 1.0), &frames[a], &frames[b])
                .map(|found| found.len());
            let moved = matcher.detector.backend != backend || matcher.glue.backend != backend;
            match found {
                Some(found) if !moved => Ok((started.elapsed().as_secs_f64() * 1e3, found)),
                _ => Err("it could not run".to_string()),
            }
        };
        // Warmup also compiles the models on DirectML/QNN/CUDA.
        run(0, 1)?;
        let loop_start = Instant::now();
        let (mut find, mut pair, mut found, mut done) = (0.0, 0.0, 0usize, 0usize);
        for b in 2..FRAMES {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            if b >= 4 && loop_start.elapsed() >= budget {
                break;
            }
            let first = run(b - 1, b)?;
            let again = run(b - 1, b)?;
            find += (first.0 - again.0).max(0.0);
            pair += again.0;
            found += again.1;
            done += 1;
        }
        if done == 0 {
            return Err("cancelled".to_string());
        }
        let count = done as f64;
        Ok(TrackingBench {
            model: kind.file,
            backend: backend.label(),
            is_cpu: backend.is_cpu(),
            detect_ms: find / count,
            match_ms: pair / count,
            matches: found / done,
            open_ms,
        })
    }

    pub(super) fn matches(
        &mut self,
        src: Picture,
        dst: Picture,
        a: &TrackFrame,
        b: &TrackFrame,
    ) -> Option<Vec<super::Match>> {
        for (i, frame) in [(src, a), (dst, b)] {
            let entry = if let Some(pos) = self.cache.iter().position(|v| v.0 == i) {
                self.cache.remove(pos)?
            } else {
                (i, Features::extract(&mut self.detector, self.kind, frame)?)
            };
            self.cache.push_front(entry);
            self.cache.truncate(CACHED);
        }
        let (a, b) = (&self.cache.get(1)?.1, &self.cache.front()?.1);
        let numbers = self.kind.numbers;
        let pad = self.glue.backend.compiles_per_size().then_some(self.kind.points);
        self.glue.run(|glue| {
            // A match with a blank point has no position, so `read` drops it.
            let out = glue.run(ort::inputs![
                "kpts0"=>rows(&a.normalized,2,pad)?, "kpts1"=>rows(&b.normalized,2,pad)?,
                "desc0"=>rows(&a.desc,numbers,pad)?, "desc1"=>rows(&b.desc,numbers,pad)?
            ])?;
            Ok(Self::read(&out, a, b))
        })?
    }

    fn read(out: &SessionOutputs, a: &Features, b: &Features) -> Option<Vec<super::Match>> {
        let (dims, indices) = out.get("matches").or_else(|| out.get("matches0"))?.try_extract_tensor::<i64>().ok()?;
        let columns = *dims.last()? as usize;
        if !matches!(columns, 2 | 3) {
            return None;
        }
        let scores = out
            .get("mscores")
            .or_else(|| out.get("mscores0"))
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

/// Sides of the picture that the mask model works on.
const MASK_SIDE: usize = 512;

fn mask_sizes() -> Sizes {
    vec![("batch_size", 1), ("height", MASK_SIDE), ("width", MASK_SIDE)]
}

pub(crate) struct Matting(Model);
impl Matting {
    pub(crate) fn new(dir: &Path) -> Option<Self> {
        Some(Self(Model::new(dir.join("modnet.onnx"), mask_sizes())?))
    }
    pub(crate) fn mask(&mut self, frame: &FrameBuffer) -> Option<ForegroundMask> {
        const SIDE: usize = MASK_SIDE;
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
        self.0.run(|net| {
            let input = TensorRef::from_array_view(([1, 3, SIDE, SIDE], &*data))?;
            let out = net.run(ort::inputs![input])?;
            let Some(value) = out.values().next() else { return Ok(None) };
            let (_, mask) = value.try_extract_tensor::<f32>()?;
            Ok(ForegroundMask::new(SIDE, SIDE, mask.to_vec()))
        })?
    }
}

#[test]
fn an_unusable_runtime_is_an_error_rather_than_a_hang() {
    assert!(check_runtime(Path::new("nonexistent_runtime")).is_err());
    #[cfg(windows)]
    assert!(check_runtime(Path::new("kernel32.dll")).unwrap_err().contains("is not ONNX Runtime"));
}

#[test]
#[ignore = "requires ONNX Runtime and the models"]
fn a_model_that_fails_on_the_gpu_moves_to_the_cpu() {
    let path = options::models_dir().unwrap().join("modnet.onnx");
    let mut model = Model::new(path, Sizes::new()).unwrap();
    model.backend = Backend::DirectMlGpu;
    let tries = std::cell::Cell::new(0);
    let result = model.run(|_| {
        tries.set(tries.get() + 1);
        if tries.get() == 1 { Err(ort::Error::new("the driver gave up")) } else { Ok(7) }
    });
    assert_eq!((result, tries.get(), model.backend), (Some(7), 2, Backend::Cpu));
    assert_eq!(model.run(|_| Err::<(), _>(ort::Error::new("still failing"))), None);
}

#[test]
#[ignore = "requires ONNX Runtime and the models"]
fn a_model_that_is_slow_on_the_gpu_moves_to_the_cpu() {
    // Timings are kept per file, so this needs one that no other test uses.
    let folder = std::env::temp_dir().join(format!("restframe-pace-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    for (name, slow, expected) in [("slow.onnx", 60, Backend::Cpu), ("quick.onnx", 1, Backend::DirectMlGpu)] {
        let path = folder.join(name);
        std::fs::copy(options::models_dir().unwrap().join("modnet.onnx"), &path).unwrap();
        let mut model = Model { backend: Backend::DirectMlGpu, ..Model::new(path.clone(), Sizes::new()).unwrap() };
        let runs = std::cell::Cell::new(0);
        for _ in 0..5 {
            model.run(|_| {
                runs.set(runs.get() + 1);
                // The first three are on the device it started with.
                std::thread::sleep(std::time::Duration::from_millis(if runs.get() <= 3 { slow } else { 1 }));
                Ok(())
            }).unwrap();
        }
        assert_eq!(model.backend, expected, "{name}");
        // The next one starts on the right device.
        assert_eq!(cpu_is_faster(&path), (slow > 30).then_some(true));
    }
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn only_a_steadily_slow_device_is_compared() {
    let run = |pace: &mut Pace, ms: u64| pace.is_slow(Instant::now() - std::time::Duration::from_millis(ms));
    // Compiling makes the first run slow on any device.
    let mut quick = Pace::default();
    assert!(![900, 5, 400, 5].map(|ms| run(&mut quick, ms)).contains(&true));
    let mut slow = Pace::default();
    assert_eq!([900, 400, 300, 300].map(|ms| run(&mut slow, ms)), [false, false, true, false]);
}

#[test]
fn the_npu_needs_both_its_add_on_and_a_compiled_model() {
    let root = std::env::temp_dir().join(format!("restframe-npu-{}", std::process::id()));
    std::fs::create_dir_all(root.join("npu")).unwrap();
    let model = root.join("modnet.onnx");
    assert_eq!(npu_copy(&model), None);
    std::fs::write(root.join("npu/modnet.onnx"), "").unwrap();
    assert_eq!(npu_copy(&model), None);
    std::fs::write(root.join("npu").join(NPU_ADD_ON), "").unwrap();
    assert_eq!(npu_copy(&model), Some(root.join("npu/modnet.onnx")));
    assert_eq!(npu_copy(&root.join("superpoint.onnx")), None);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_strongest_points_are_kept_with_their_descriptors() {
    let kind = &DETECTORS[0];
    let count = kind.points + 100;
    let points: Vec<_> = (0..count).flat_map(|i| [i as f32, 0.0]).collect();
    let desc: Vec<_> = (0..count).flat_map(|i| [i as f32; 256]).collect();
    // The 100 weakest are spread over the list.
    let scores: Vec<_> = (0..count).map(|i| if i % 6 == 0 && i < 600 { 0.1 } else { 0.5 + i as f32 * 1e-4 }).collect();
    let (kept, kept_desc) = strongest(points.clone(), &desc, kind, Some(&scores));
    assert_eq!((kept.len(), kept_desc.len()), (2 * kind.points, 256 * kind.points));
    for (k, point) in kept.as_chunks::<2>().0.iter().enumerate() {
        assert!(scores[point[0] as usize] > 0.1);
        assert!(kept_desc[256 * k..][..256].iter().all(|&d| d == point[0]));
    }
    assert!(kept.as_chunks::<2>().0.iter().is_sorted_by(|a, b| a[0] < b[0]));
    // Scores are optional, and a short list is left alone.
    assert_eq!(strongest(points.clone(), &desc, kind, None).0.len(), 2 * kind.points);
    assert_eq!(strongest(points[..8].to_vec(), &desc[..1024], kind, None).0, points[..8]);
}

#[test]
fn only_devices_that_compile_for_each_size_get_a_fixed_one() {
    for backend in [Backend::DirectMlGpu, Backend::DirectMlNpu, Backend::QnnHtp, Backend::QnnGpu] {
        assert!(backend.compiles_per_size());
    }
    for backend in [Backend::Cpu, Backend::Cuda, Backend::Npu] {
        assert!(!backend.compiles_per_size());
    }
}

#[test]
fn missing_weights_do_not_initialize_runtime() {
    let dir = std::path::Path::new("nonexistent_model_dir");
    assert!(Matcher::new(dir, None).is_none());
    assert!(Matting::new(dir).is_none());
}

#[test]
fn parse_device_choice_accepts_known_aliases_and_rejects_unknown() {
    assert_eq!(parse_device_choice(None).unwrap(), DeviceChoice::Auto);
    assert_eq!(parse_device_choice(Some("")).unwrap(), DeviceChoice::Auto);
    assert_eq!(parse_device_choice(Some(" AUTO ")).unwrap(), DeviceChoice::Auto);
    assert_eq!(parse_device_choice(Some("cpu")).unwrap(), DeviceChoice::Cpu);
    assert_eq!(parse_device_choice(Some("CUDA")).unwrap(), DeviceChoice::Cuda);
    assert_eq!(parse_device_choice(Some("gpu")).unwrap(), DeviceChoice::Gpu);
    assert_eq!(parse_device_choice(Some("Npu")).unwrap(), DeviceChoice::Npu);
    assert_eq!(parse_device_choice(Some("qnn")).unwrap(), DeviceChoice::QnnHtp);
    assert_eq!(parse_device_choice(Some("qnn-htp")).unwrap(), DeviceChoice::QnnHtp);
    assert_eq!(parse_device_choice(Some("qnn-npu")).unwrap(), DeviceChoice::QnnHtp);
    assert_eq!(parse_device_choice(Some("qnn-gpu")).unwrap(), DeviceChoice::QnnGpu);
    assert_eq!(parse_device_choice(Some("directml")).unwrap(), DeviceChoice::DirectMlGpu);
    assert_eq!(parse_device_choice(Some("dml")).unwrap(), DeviceChoice::DirectMlGpu);
    assert_eq!(parse_device_choice(Some("directml-gpu")).unwrap(), DeviceChoice::DirectMlGpu);
    assert_eq!(parse_device_choice(Some("dml-gpu")).unwrap(), DeviceChoice::DirectMlGpu);
    assert_eq!(parse_device_choice(Some("directml-npu")).unwrap(), DeviceChoice::DirectMlNpu);
    assert_eq!(parse_device_choice(Some("dml-npu")).unwrap(), DeviceChoice::DirectMlNpu);
    assert!(parse_device_choice(Some("tpu")).unwrap_err().contains("tpu"));
}

#[test]
fn plan_backends_orders_available_eps_and_respects_overrides() {
    let none = AvailableEps::default();
    let cuda = AvailableEps { cuda: true, ..none };
    let qnn = AvailableEps { qnn: true, ..none };
    let dml = AvailableEps { directml: true, ..none };
    let qnn_dml = AvailableEps { qnn: true, directml: true, cuda: false };

    assert_eq!(plan_backends(DeviceChoice::Auto, none), vec![Backend::Cpu]);
    assert_eq!(plan_backends(DeviceChoice::Auto, cuda), vec![Backend::Cuda, Backend::Cpu]);
    assert_eq!(
        plan_backends(DeviceChoice::Auto, qnn),
        vec![Backend::QnnHtp, Backend::QnnGpu, Backend::Cpu]
    );
    assert_eq!(plan_backends(DeviceChoice::Auto, dml), vec![Backend::DirectMlGpu, Backend::Cpu]);
    assert_eq!(
        plan_backends(DeviceChoice::Auto, qnn_dml),
        vec![Backend::QnnHtp, Backend::QnnGpu, Backend::DirectMlGpu, Backend::Cpu]
    );

    assert_eq!(plan_backends(DeviceChoice::Cpu, qnn_dml), vec![Backend::Cpu]);
    assert_eq!(
        plan_backends(DeviceChoice::Gpu, qnn_dml),
        vec![Backend::DirectMlGpu, Backend::QnnGpu, Backend::Cpu]
    );
    assert_eq!(
        plan_backends(DeviceChoice::Gpu, AvailableEps { cuda: true, qnn: true, directml: true }),
        vec![Backend::Cuda, Backend::DirectMlGpu, Backend::QnnGpu, Backend::Cpu]
    );
    assert_eq!(
        plan_backends(DeviceChoice::Npu, qnn_dml),
        vec![Backend::QnnHtp, Backend::DirectMlNpu, Backend::Cpu]
    );
    assert_eq!(plan_backends(DeviceChoice::Npu, none), vec![Backend::Cpu]);

    assert_eq!(plan_backends(DeviceChoice::Cuda, none), vec![Backend::Cuda, Backend::Cpu]);
    assert_eq!(plan_backends(DeviceChoice::QnnHtp, none), vec![Backend::QnnHtp, Backend::Cpu]);
    assert_eq!(plan_backends(DeviceChoice::QnnGpu, none), vec![Backend::QnnGpu, Backend::Cpu]);
    assert_eq!(
        plan_backends(DeviceChoice::DirectMlGpu, none),
        vec![Backend::DirectMlGpu, Backend::Cpu]
    );
    assert_eq!(
        plan_backends(DeviceChoice::DirectMlNpu, none),
        vec![Backend::DirectMlNpu, Backend::Cpu]
    );
}
