//! Temporary files, and deleting those of a Restframe that crashed or was ended.
//!
//! Everything is normally deleted by whoever made it. That does not happen when
//! the process dies, so names say which process they belong to, and the next
//! Restframe deletes what belongs to a process that is gone.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Marks files and folders that are still being written. They are next to the
/// finished ones, so that they only have to be renamed.
pub(super) const PARTIAL_MARK: &str = ".restframe-partial-";

/// The frames and sound of an open video.
pub(super) const VIDEO: &str = "restframe_vid_";
/// Temporary files created by the system benchmark.
pub(super) const BENCH: &str = "restframe_bench_";
/// The sound of an export.
pub(super) const AUDIO: &str = "restframe_exp_audio_";
/// Says where an unfinished result is.
const NOTE: &str = "restframe_partial_";

/// Folders of the Lightroom plugin. Their names have the time instead of a process.
const LIGHTROOM: [&str; 4] = ["restframe_panogif_", "restframe_panorama_", "restframe_export_", "restframe_task_"];
const LIGHTROOM_AGE: Duration = Duration::from_secs(24 * 3600);

/// A path in the temp folder that nothing else uses.
pub(super) fn temp_path(kind: &str, extension: &str) -> PathBuf {
    // A batch and the preview can open videos in the same millisecond.
    static MADE: AtomicUsize = AtomicUsize::new(0);
    let made = MADE.fetch_add(1, Ordering::Relaxed);
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis();
    std::env::temp_dir().join(format!("{kind}{}_{made}_{now}{extension}", std::process::id()))
}

/// Delete a file or a folder, waiting out the short locks that virus scanners
/// take. It is fine if it is already gone.
pub(super) fn delete(path: &Path) -> io::Result<()> {
    let mut attempts = 0;
    loop {
        match delete_once(path) {
            Err(_) if attempts < 9 => {
                attempts += 1;
                std::thread::sleep(Duration::from_millis(100));
            }
            result => return result,
        }
    }
}

fn delete_once(path: &Path) -> io::Result<()> {
    let result = fs::symlink_metadata(path)
        .and_then(|found| if found.is_dir() { fs::remove_dir_all(path) } else { fs::remove_file(path) });
    match result {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

/// A result that is being written, in a file or folder whose name has
/// [`PARTIAL_MARK`]. It is deleted unless it gets [`finished`](Self::finished).
///
/// It can be in any folder, so a note in the temp folder says where.
pub(super) struct Unfinished {
    path: PathBuf,
    note: Option<PathBuf>,
}

impl Unfinished {
    pub fn new(path: PathBuf) -> Self {
        let note = temp_path(NOTE, ".txt");
        // Without a note it can still be written. It just stays after a crash.
        let written = std::path::absolute(&path).ok()
            .and_then(|full| fs::write(&note, full.to_str()?).ok());
        Self { path, note: written.map(|()| note) }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// It is whole now. From here on it may be the only copy of the result, so
    /// it is never deleted, even if it cannot be given its real name.
    pub fn finished(mut self) -> PathBuf {
        if let Some(note) = self.note.take() {
            let _ = delete(&note);
        }
        std::mem::take(&mut self.path)
    }
}

impl Drop for Unfinished {
    fn drop(&mut self) {
        if self.path.as_os_str().is_empty() {
            return;
        }
        // The note stays if this fails, so that the next Restframe tries again.
        if delete(&self.path).is_ok() {
            if let Some(note) = &self.note {
                let _ = delete(note);
            }
        }
    }
}

/// Delete what Restframes that are no longer running left behind. Call it once
/// at the start. It can take a while if there are many frames.
pub fn remove() {
    remove_from(&std::env::temp_dir(), SystemTime::now(), &is_running);
    #[cfg(feature = "ml")]
    super::downloads::remove_all_leftovers();
}

fn remove_from(temp: &Path, now: SystemTime, is_running: &dyn Fn(u32) -> bool) {
    for entry in fs::read_dir(temp).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Ok(kind) = entry.file_type() else { continue };
        let abandoned = |prefix| owner(name, prefix).is_some_and(|process| !is_running(process));
        let old = || LIGHTROOM.iter().any(|prefix| lightroom_time(name, prefix)
            .and_then(|made| now.duration_since(made).ok()).is_some_and(|age| age > LIGHTROOM_AGE));

        // Whatever cannot be deleted now is left for the next start.
        if kind.is_dir() && (abandoned(VIDEO) || abandoned(BENCH) || old()) || kind.is_file() && abandoned(AUDIO) {
            let _ = delete_once(&entry.path());
        } else if kind.is_file() && abandoned(NOTE) {
            let result = fs::read_to_string(entry.path()).map(PathBuf::from);
            let ours = |path: &PathBuf| path.is_absolute() && owner(name, NOTE).is_some_and(|process| is_partial(path, process));
            // Other people may be able to write to the temp folder, so a note
            // cannot have just anything deleted.
            if result.ok().filter(ours).is_none_or(|path| delete_once(&path).is_ok()) {
                let _ = delete_once(&entry.path());
            }
        }
    }
}

/// The number at the start of what follows `prefix`.
fn number(name: &str, prefix: &str) -> Option<u64> {
    let rest = name.strip_prefix(prefix)?;
    rest[..rest.find(|c: char| !c.is_ascii_digit())?].parse().ok()
}

/// The process that made a temporary file.
fn owner(name: &str, prefix: &str) -> Option<u32> {
    number(name, prefix)?.try_into().ok()
}

fn lightroom_time(name: &str, prefix: &str) -> Option<SystemTime> {
    UNIX_EPOCH.checked_add(Duration::from_secs(number(name, prefix)?))
}

/// Whether this is the name of an unfinished result of `process`.
fn is_partial(path: &Path, process: u32) -> bool {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    name.rsplit_once(PARTIAL_MARK).is_some_and(|(_, rest)| {
        rest.strip_prefix(&process.to_string()).is_some_and(|rest| !rest.starts_with(|c: char| c.is_ascii_digit()))
    })
}

/// Whether there is a process with this number. It may be another program that
/// got the number later. Then the files stay until that one has ended as well.
#[cfg(windows)]
fn is_running(process: u32) -> bool {
    use std::os::raw::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, process: u32) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const ERROR_INVALID_PARAMETER: i32 = 87;
    const WAIT_OBJECT_0: u32 = 0;
    // SAFETY: takes plain numbers. The handle is checked before it is used, and
    // closed once.
    unsafe {
        let handle = OpenProcess(SYNCHRONIZE, 0, process);
        if handle.is_null() {
            // Other errors are about a process that exists, such as one of another user.
            return io::Error::last_os_error().raw_os_error() != Some(ERROR_INVALID_PARAMETER);
        }
        // A process that has ended can still be opened while others know it.
        let ended = WaitForSingleObject(handle, 0) == WAIT_OBJECT_0;
        CloseHandle(handle);
        !ended
    }
}

#[cfg(unix)]
fn is_running(process: u32) -> bool {
    extern "C" {
        fn kill(process: i32, signal: i32) -> i32;
    }
    // Zero and negative numbers stand for groups of processes.
    let Some(process) = i32::try_from(process).ok().filter(|&process| process > 0) else { return false };
    // SAFETY: signal 0 only checks whether the process exists.
    let found = unsafe { kill(process, 0) == 0 };
    // A process of another user exists, but may not be signalled.
    found || io::Error::last_os_error().kind() == io::ErrorKind::PermissionDenied
}

#[cfg(not(any(windows, unix)))]
fn is_running(_: u32) -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("restframe-leftovers-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn file(&self, name: &str, text: &str) -> PathBuf {
            let path = self.0.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, text).unwrap();
            path
        }

        fn names(&self) -> Vec<String> {
            let mut names: Vec<_> = fs::read_dir(&self.0).unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect();
            names.sort();
            names
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Process 7 is running, and no other.
    fn sweep(folder: &Folder) {
        remove_from(&folder.0, UNIX_EPOCH + Duration::from_secs(1_800_000_000), &|process| process == 7);
    }

    #[test]
    fn only_files_of_processes_that_ended_are_deleted() {
        let temp = Folder::new("temp");
        for gone in [
            "restframe_vid_8_0_1798839944399/frame_000001.png",
            "restframe_vid_77_12_1798839944399/preview.wav",
            "restframe_exp_audio_8_0.wav",
            "restframe_exp_audio_8_0_1798839944399.wav",
            "restframe_panogif_1799000000_1234/manifest.txt",
        ] {
            temp.file(gone, "");
        }
        let kept = [
            "restframe_exp_audio_7_0.wav",
            "restframe_export_1799990000_1234/manifest.txt",
            "restframe_vid_7_0_1798839944399/frame_000001.png",
            "restframe_vid_8_notes.txt",
            "restframe_vid_mine/frame_000001.png",
            "someone_vid_8_0_1/frame_000001.png",
        ];
        for name in kept {
            temp.file(name, "");
        }
        sweep(&temp);
        assert_eq!(temp.names(), kept.map(|name| name.split('/').next().unwrap()));
    }

    #[test]
    fn notes_lead_to_unfinished_results_and_to_nothing_else() {
        let (temp, output) = (Folder::new("notes"), Folder::new("output"));
        let note = |name: &str, path: &Path| temp.file(name, path.to_str().unwrap());
        note("restframe_partial_8_0_1.txt", &output.file("a.restframe-partial-8.mp4", ""));
        let frames = output.file("b.restframe-partial-8/b_00000.png", "");
        note("restframe_partial_8_1_1.txt", frames.parent().unwrap());
        note("restframe_partial_8_2_1.txt", &output.0.join("gone.restframe-partial-8.mp4"));
        note("restframe_partial_8_3_1.txt", &output.file("holiday.mp4", ""));
        note("restframe_partial_8_4_1.txt", &output.file("c.restframe-partial-88.mp4", ""));
        note("restframe_partial_8_5_1.txt", Path::new("d.restframe-partial-8.mp4"));
        note("restframe_partial_7_0_1.txt", &output.file("e.restframe-partial-7.mp4", ""));
        // Nothing says whether this one was finished.
        output.file("f.restframe-partial-8.mp4", "");
        sweep(&temp);
        assert_eq!(temp.names(), ["restframe_partial_7_0_1.txt"]);
        assert_eq!(output.names(), [
            "c.restframe-partial-88.mp4", "e.restframe-partial-7.mp4", "f.restframe-partial-8.mp4", "holiday.mp4",
        ]);
    }

    #[test]
    fn a_result_is_noted_until_it_is_finished_or_deleted() {
        let output = Folder::new("result");
        let start = |name: &str| {
            let path = output.file(&format!("{name}{PARTIAL_MARK}{}.mp4", std::process::id()), "");
            let unfinished = Unfinished::new(path.clone());
            let note = unfinished.note.clone().unwrap();
            assert_eq!(fs::read_to_string(&note).unwrap(), path.to_str().unwrap());
            assert!(is_partial(&path, owner(note.file_name().unwrap().to_str().unwrap(), NOTE).unwrap()));
            (unfinished, path, note)
        };
        let (cancelled, path, note) = start("cancelled");
        drop(cancelled);
        assert!(!path.exists() && !note.exists());

        let (whole, path, note) = start("whole");
        assert_eq!(whole.finished(), path);
        assert!(path.exists() && !note.exists());
    }

    #[test]
    fn running_processes_are_told_from_ended_ones() {
        assert!(is_running(std::process::id()));
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        let mut child = command.arg("--list").stdout(std::process::Stdio::null()).spawn().unwrap();
        child.wait().unwrap();
        // On Windows `child` still knows the process, so its number is not reused.
        assert!(!is_running(child.id()));
    }
}
