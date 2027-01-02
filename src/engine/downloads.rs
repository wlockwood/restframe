//! Gets the AI models and ONNX Runtime from the projects that publish them.
//!
//! Every download is pinned to one version, and only kept if its checksum
//! matches, because ONNX Runtime is code that Restframe then runs.
use super::options::{data_dir, models_dir};
use crate::solver::ml::{runtime_error, runtime_ready, retry_runtime, Detector};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
    thread::JoinHandle,
    time::Duration,
};

// Each system needs only some of these.
#[allow(dead_code)]
#[derive(Debug, PartialEq)]
enum Kind {
    File,
    /// A file inside a zip archive, where its compressed bytes start. Only
    /// those are downloaded, because the rest is ten times as large.
    Zipped(u64),
    /// A file inside a .tar.gz archive.
    Tarred(&'static str),
}

#[derive(Debug, PartialEq)]
struct Item {
    /// The name it is saved under.
    file: &'static str,
    url: &'static str,
    kind: Kind,
    /// Bytes to download.
    size: u64,
    /// Checksum of the saved file, or of the archive for [`Kind::Tarred`].
    sha256: &'static str,
}

const DISK: [Item; 2] = [
    Item {
        file: "disk.onnx",
        url: "https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v1.0.0/disk.onnx",
        kind: Kind::File,
        size: 4_418_235,
        sha256: "f02f18e254bd52d978981c715a4e7961f15afaa23290379b9b357f6745df12c4",
    },
    Item {
        file: "lightglue_disk.onnx",
        url: "https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v1.0.0/disk_lightglue_fused_cpu.onnx",
        kind: Kind::File,
        size: 45_767_476,
        sha256: "2528772049c4d745102a389cb87ad0326d30bb3f4dbdf6520fee4fa04786e029",
    },
];
const MODNET: [Item; 1] = [Item {
    file: "modnet.onnx",
    url: "https://huggingface.co/Xenova/modnet/resolve/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx",
    kind: Kind::File,
    size: 25_888_640,
    sha256: "07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9",
}];
const SUPERPOINT: [Item; 2] = [
    Item {
        file: "superpoint.onnx",
        url: "https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v1.0.0/superpoint.onnx",
        kind: Kind::File,
        size: 5_272_808,
        sha256: "234d12c9f523292efb34e0ca513b011050b0c052700da9c01787b9356a1138d2",
    },
    Item {
        file: "lightglue_sp.onnx",
        url: "https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v1.0.0/superpoint_lightglue_fused_cpu.onnx",
        kind: Kind::File,
        size: 45_634_561,
        sha256: "4f44f440bc08f71afc2ba619d33154d395284001c1387b14a3b58a3224f9490e",
    },
];

/// ONNX Runtime for this computer. Empty if nobody publishes one.
// The runtime comes last, so that it is never found without its DirectML.
#[cfg(all(windows, target_arch = "x86_64"))]
const RUNTIME: &[Item] = &[
    Item {
        file: "DirectML.dll",
        url: "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg",
        kind: Kind::Zipped(142_873_434),
        size: 9_332_741,
        sha256: "9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1",
    },
    Item {
        file: "onnxruntime.dll",
        url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg",
        kind: Kind::Zipped(6_342_542),
        size: 6_039_111,
        sha256: "e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40",
    },
];
#[cfg(all(windows, target_arch = "aarch64"))]
const RUNTIME: &[Item] = &[
    Item {
        file: "DirectML.dll",
        url: "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg",
        kind: Kind::Zipped(1_468),
        size: 9_202_115,
        sha256: "77b0db83ff903f2323f5caf538499d75af6038bbea23b7959f7d232d9a4ab9d4",
    },
    Item {
        file: "onnxruntime.dll",
        url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg",
        kind: Kind::Zipped(421_286),
        size: 5_908_897,
        sha256: "939fa0be435d253eadd9e394ee94ad6b6ac1878c83b64118bb4bda669eb0e28c",
    },
];
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const RUNTIME: &[Item] = &[Item {
    file: "libonnxruntime.so",
    url: "https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-linux-x64-1.24.4.tgz",
    kind: Kind::Tarred("onnxruntime-linux-x64-1.24.4/lib/libonnxruntime.so.1.24.4"),
    size: 8_155_822,
    sha256: "3a211fbea252c1e66290658f1b735b772056149f28321e71c308942cdb54b747",
}];
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const RUNTIME: &[Item] = &[Item {
    file: "libonnxruntime.so",
    url: "https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-linux-aarch64-1.24.4.tgz",
    kind: Kind::Tarred("onnxruntime-linux-aarch64-1.24.4/lib/libonnxruntime.so.1.24.4"),
    size: 7_181_958,
    sha256: "866109a9248d057671a039b9d725be4bd86888e3754140e6701ec621be9d4d7e",
}];
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const RUNTIME: &[Item] = &[Item {
    file: "libonnxruntime.dylib",
    url: "https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-osx-arm64-1.24.4.tgz",
    kind: Kind::Tarred("onnxruntime-osx-arm64-1.24.4/lib/libonnxruntime.1.24.4.dylib"),
    size: 30_937_282,
    sha256: "93787795f47e1eee369182e43ed51b9e5da0878ab0346aecf4258979b8bba989",
}];
// The last version for Intel Macs.
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
const RUNTIME: &[Item] = &[Item {
    file: "libonnxruntime.dylib",
    url: "https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-osx-x86_64-1.23.2.tgz",
    kind: Kind::Tarred("onnxruntime-osx-x86_64-1.23.2/lib/libonnxruntime.1.23.2.dylib"),
    size: 11_676_322,
    sha256: "d10359e16347b57d9959f7e80a225a5b4a66ed7d7e007274a15cae86836485a6",
}];
#[cfg(not(all(
    any(windows, target_os = "linux", target_os = "macos"),
    any(target_arch = "x86_64", target_arch = "aarch64"),
)))]
const RUNTIME: &[Item] = &[];

/// Where a downloaded ONNX Runtime is kept. Change the number with the version,
/// or computers that have the old one keep it.
fn runtime_folder() -> Option<PathBuf> {
    Some(data_dir()?.join("runtime-1"))
}

/// The downloaded ONNX Runtime, if there is one.
pub(crate) fn runtime_library() -> Option<PathBuf> {
    let path = runtime_folder()?.join(RUNTIME.last()?.file);
    path.is_file().then_some(path)
}

/// Whether Restframe may download without being asked.
pub fn allowed() -> bool {
    std::env::var_os("RESTFRAME_NO_DOWNLOAD").is_none_or(|value| value.is_empty())
}

/// Which files to get, and where they go. Nothing if the AI could not run anyway.
fn missing(models: &Path, runtime: &Path, ready: bool, superpoint: bool) -> Vec<(&'static Item, PathBuf)> {
    if !ready && RUNTIME.is_empty() {
        return Vec::new();
    }
    let mut wanted = Vec::new();
    let mut add = |items: &'static [Item], folder: &Path| {
        let absent = items.iter().map(|item| (item, folder.join(item.file))).filter(|(_, path)| !path.is_file());
        wanted.extend(absent);
    };
    if !ready {
        add(RUNTIME, runtime);
    }
    if superpoint {
        add(&SUPERPOINT, models);
    } else if Detector::installed(models).is_none() {
        add(&DISK, models);
    }
    add(&MODNET, models);
    wanted
}

/// Files on their way, in a thread of their own.
pub struct Download {
    total: u64,
    done: AtomicU64,
    cancelled: AtomicBool,
    result: OnceLock<Result<(), String>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Download {
    /// Get what the AI features still need, or nothing if they have it all.
    /// `superpoint` gets SuperPoint instead of DISK. Its license allows only
    /// noncommercial research, so the person has to ask for it.
    pub fn start(superpoint: bool) -> Option<Arc<Self>> {
        let files = missing(&models_dir()?, &runtime_folder()?, runtime_ready(), superpoint);
        if files.is_empty() {
            return None;
        }
        let download = Arc::new(Self {
            total: files.iter().map(|(item, _)| item.size).sum(),
            done: AtomicU64::new(0),
            cancelled: AtomicBool::new(false),
            result: OnceLock::new(),
            thread: Mutex::new(None),
        });
        let work = Arc::clone(&download);
        let thread = std::thread::spawn(move || {
            for (_, path) in &files {
                remove_leftovers(path);
            }
            let result = files.iter().try_for_each(|(item, path)| work.get(item, path)).and_then(|()| {
                retry_runtime();
                runtime_error().map_or(Ok(()), |reason| Err(format!("ONNX Runtime does not work here ({reason})")))
            });
            let _ = work.result.set(result);
        });
        *download.thread.lock().unwrap() = Some(thread);
        Some(download)
    }

    /// Bytes that [`Download::start`] would get.
    pub fn size(superpoint: bool) -> u64 {
        let folders = models_dir().zip(runtime_folder());
        let files = folders.map(|(models, runtime)| missing(&models, &runtime, runtime_ready(), superpoint));
        files.iter().flatten().map(|(item, _)| item.size).sum()
    }

    /// Bytes downloaded, and bytes in all.
    pub fn progress(&self) -> (u64, u64) {
        (self.done.load(Ordering::Relaxed).min(self.total), self.total)
    }

    /// How it ended, once it has.
    pub fn result(&self) -> Option<&Result<(), String>> {
        self.result.get()
    }

    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Stop and remove the unfinished file. Finished ones are kept.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.lock().unwrap().take() {
            let _ = thread.join();
        }
    }

    fn get(&self, item: &Item, path: &Path) -> Result<(), String> {
        let name = item.file;
        let failed = |error: io::Error| format!("{name} could not be saved ({error})");
        let folder = path.parent().unwrap_or(Path::new(""));
        fs::create_dir_all(folder).map_err(failed)?;
        // Another copy of Restframe may be getting the same file.
        let part = Part(folder.join(format!("{name}.{}.part", std::process::id())));
        let before = self.done.load(Ordering::Relaxed);
        self.fetch(item, &part.0, before)?;
        self.done.store(before + item.size, Ordering::Relaxed);

        let unpacked = Part(part.0.with_extension("new"));
        let check = |path: &Path| match checksum(path) {
            Ok(sum) if sum == item.sha256 => Ok(()),
            Ok(_) => Err(format!("{name} is not the file that was expected, so it was not kept")),
            Err(error) => Err(failed(error)),
        };
        let ready = match item.kind {
            Kind::File => {
                check(&part.0)?;
                &part
            }
            Kind::Zipped(_) => {
                let mut from = flate2::read::DeflateDecoder::new(File::open(&part.0).map_err(failed)?);
                let mut to = File::create(&unpacked.0).map_err(failed)?;
                io::copy(&mut from, &mut to).map_err(failed)?;
                drop(to);
                check(&unpacked.0)?;
                &unpacked
            }
            Kind::Tarred(member) => {
                check(&part.0)?;
                let to = File::create(&unpacked.0).map_err(failed)?;
                let status = Command::new("tar").arg("-xzOf").arg(&part.0).arg(member).stdout(to).status().map_err(failed)?;
                if !status.success() {
                    return Err(format!("{name} could not be unpacked"));
                }
                &unpacked
            }
        };
        fs::rename(&ready.0, path).or_else(|error| if path.is_file() { Ok(()) } else { Err(failed(error)) })
    }

    /// curl comes with Windows and macOS, and knows their certificates.
    fn fetch(&self, item: &Item, part: &Path, before: u64) -> Result<(), String> {
        let mut command = curl();
        command
            .args(["--fail", "--location", "--silent", "--show-error", "--proto", "=https", "--retry", "2"])
            .args(["--connect-timeout", "15", "--speed-limit", "1000", "--speed-time", "30"])
            // Stops a server that sends the whole archive instead of one part.
            .args(["--max-filesize", &item.size.to_string()]);
        if let Kind::Zipped(start) = item.kind {
            command.args(["--range", &format!("{start}-{}", start + item.size - 1)]);
        }
        command.arg("--output").arg(part).arg(item.url);
        let mut child = command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| format!("curl, which downloads files, could not be started ({error})"))?;
        let status = loop {
            if self.cancelled() {
                let _ = child.kill();
                let _ = child.wait();
                return Err("The download was cancelled".into());
            }
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                Err(error) => return Err(format!("{} could not be downloaded ({error})", item.file)),
            }
            let size = fs::metadata(part).map_or(0, |file| file.len());
            self.done.store(before + size.min(item.size), Ordering::Relaxed);
        };
        if status.success() {
            return Ok(());
        }
        let mut reason = String::new();
        if let Some(mut stderr) = child.stderr.take() {
            let _ = stderr.read_to_string(&mut reason);
        }
        let reason = reason.lines().last().unwrap_or("").trim();
        Err(format!("{} could not be downloaded ({reason})", item.file))
    }
}

/// An unfinished file. Nothing is left of it, unless it was renamed.
struct Part(PathBuf);

impl Drop for Part {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Delete what was left of any download, also of files that are there by now.
pub(super) fn remove_all_leftovers() {
    let models = DISK.iter().chain(&MODNET).chain(&SUPERPOINT);
    for (folder, items) in [(models_dir(), models.collect::<Vec<_>>()), (runtime_folder(), RUNTIME.iter().collect())] {
        for (folder, item) in folder.iter().flat_map(|folder| items.iter().map(move |item| (folder, item))) {
            remove_leftovers(&folder.join(item.file));
        }
    }
}

/// Delete what a Restframe that was ended midway left of a file.
fn remove_leftovers(path: &Path) {
    let (Some(folder), Some(name)) = (path.parent(), path.file_name()) else { return };
    let start = format!("{}.", name.to_string_lossy());
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        let found = entry.file_name().to_string_lossy().into_owned();
        let unfinished = found.starts_with(&start) && (found.ends_with(".part") || found.ends_with(".new"));
        // A recent one may still be growing.
        let age = entry.metadata().and_then(|file| file.modified()).ok().and_then(|time| time.elapsed().ok());
        if unfinished && age.is_some_and(|age| age > Duration::from_secs(3600)) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn curl() -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let system = std::env::var_os("SystemRoot").map(|root| Path::new(&root).join("System32/curl.exe"));
        let mut command = Command::new(system.filter(|path| path.is_file()).unwrap_or_else(|| "curl".into()));
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        command
    }
    #[cfg(not(windows))]
    Command::new("curl")
}

fn checksum(path: &Path) -> io::Result<String> {
    let mut hasher = Sha256::new();
    io::copy(&mut File::open(path)?, &mut hasher)?;
    Ok(hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("restframe-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        fs::create_dir_all(&folder).unwrap();
        folder
    }

    fn names(files: &[(&Item, PathBuf)]) -> Vec<&'static str> {
        files.iter().map(|(item, _)| item.file).collect()
    }

    #[test]
    fn only_what_is_missing_is_downloaded() {
        let folder = temp("missing");
        let needed = |ready, superpoint| names(&missing(&folder, &folder.join("runtime"), ready, superpoint));
        assert_eq!(needed(true, false), ["disk.onnx", "lightglue_disk.onnx", "modnet.onnx"]);
        assert_eq!(needed(true, true), ["superpoint.onnx", "lightglue_sp.onnx", "modnet.onnx"]);
        if let Some(library) = RUNTIME.last() {
            assert!(needed(false, false).contains(&library.file));
        }

        fs::write(folder.join("disk.onnx"), "").unwrap();
        assert_eq!(needed(true, false), ["lightglue_disk.onnx", "modnet.onnx"]);
        // SuperPoint does the same work, so DISK is not needed beside it.
        for file in ["superpoint.onnx", "lightglue_sp.onnx", "modnet.onnx"] {
            fs::write(folder.join(file), "").unwrap();
        }
        assert!(needed(true, false).is_empty());
        // A runtime that is there but does not load is not downloaded over and over.
        fs::create_dir_all(folder.join("runtime")).unwrap();
        for item in RUNTIME {
            fs::write(folder.join("runtime").join(item.file), "").unwrap();
        }
        assert!(needed(false, false).is_empty());
        fs::remove_dir_all(&folder).unwrap();
    }

    fn download() -> Download {
        Download {
            total: 1,
            done: AtomicU64::new(0),
            cancelled: AtomicBool::new(false),
            result: OnceLock::new(),
            thread: Mutex::new(None),
        }
    }

    #[test]
    #[ignore = "uses the internet"]
    fn a_file_that_is_not_the_expected_one_is_not_kept() {
        let folder = temp("wrong");
        let wrong = Item { sha256: "0", ..Item { file: "disk.onnx", url: DISK[0].url, kind: Kind::File, size: DISK[0].size, sha256: "" } };
        let error = download().get(&wrong, &folder.join("disk.onnx")).unwrap_err();
        assert!(error.contains("not the file"), "{error}");
        // The whole archive is refused as well when only a part was wanted.
        let large = Item { file: "disk.onnx", url: DISK[0].url, kind: Kind::File, size: 1000, sha256: DISK[0].sha256 };
        assert!(download().get(&large, &folder.join("disk.onnx")).is_err());
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 0);
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    #[ignore = "uses the internet"]
    fn every_download_is_available_and_right() {
        let folder = temp("all");
        for item in RUNTIME.iter().chain(&DISK).chain(&MODNET).chain(&SUPERPOINT) {
            download().get(item, &folder.join(item.file)).unwrap();
        }
        assert_eq!(fs::read_dir(&folder).unwrap().count(), RUNTIME.len() + 5);
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn only_old_leftovers_are_deleted() {
        let folder = temp("leftovers");
        let old = File::create(folder.join("modnet.onnx.1.part")).unwrap();
        old.set_modified(std::time::SystemTime::now() - Duration::from_secs(7200)).unwrap();
        drop(old);
        fs::write(folder.join("modnet.onnx.2.part"), "").unwrap();
        remove_leftovers(&folder.join("modnet.onnx"));
        let left: Vec<_> = fs::read_dir(&folder).unwrap().map(|entry| entry.unwrap().file_name()).collect();
        assert_eq!(left, ["modnet.onnx.2.part"]);
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_cancelled_download_leaves_nothing() {
        let folder = temp("cancel");
        let stopped = download();
        stopped.cancelled.store(true, Ordering::Relaxed);
        assert!(stopped.get(&DISK[1], &folder.join("lightglue_disk.onnx")).is_err());
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 0);
        fs::remove_dir_all(&folder).unwrap();
    }
}
