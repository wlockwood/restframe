//! Lowering CPU priority for background render, decode, export, and Rayon
//! worker threads so heavy video work stays responsive on interactive desktops.

use std::process::Command;

#[cfg(windows)]
const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> *mut std::os::raw::c_void;
    fn SetThreadPriority(h_thread: *mut std::os::raw::c_void, n_priority: i32) -> i32;
    #[cfg(test)]
    fn GetThreadPriority(h_thread: *mut std::os::raw::c_void) -> i32;
}

/// Lower the calling thread's CPU scheduling priority.
///
/// Returns `true` if the OS accepted the priority change.
pub fn lower_current_thread_priority() -> bool {
    #[cfg(windows)]
    {
        // SAFETY: `GetCurrentThread` returns a pseudo-handle valid for the
        // calling thread; `SetThreadPriority` accepts it with no ownership.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) != 0 }
    }

    #[cfg(target_os = "macos")]
    {
        const QOS_CLASS_UTILITY: u32 = 0x11;
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: pure thread-local QoS hint taking scalar integers.
        unsafe { pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) == 0 }
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        const PRIO_PROCESS: std::os::raw::c_int = 0;
        const NICE_VALUE: std::os::raw::c_int = 10;
        extern "C" {
            fn setpriority(
                which: std::os::raw::c_int,
                who: std::os::raw::c_uint,
                prio: std::os::raw::c_int,
            ) -> std::os::raw::c_int;
        }
        // SAFETY: `who = 0` targets the calling thread under Linux NPTL.
        unsafe { setpriority(PRIO_PROCESS, 0, NICE_VALUE) == 0 }
    }

    #[cfg(not(any(windows, unix)))]
    {
        false
    }
}

/// Initialize Rayon's global thread pool so every worker thread lowers its CPU
/// priority on startup.
///
/// Safe to call multiple times: if the global pool is already initialized, this
/// is a no-op.
pub fn init_low_priority_rayon_pool() {
    let _ = rayon::ThreadPoolBuilder::new()
        .thread_name(|i| format!("restframe-worker-{i}"))
        .start_handler(|_| {
            lower_current_thread_priority();
        })
        .build_global();
}

/// Configure a background child process (e.g. `ffmpeg` / `ffprobe`) to run at
/// lower CPU priority and without flashing a console window on Windows.
pub fn configure_background_command(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
        cmd.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
    }

    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_priority_on_spawned_thread() {
        let handle = std::thread::spawn(|| {
            let ok = lower_current_thread_priority();
            #[cfg(windows)]
            {
                let prio = unsafe { GetThreadPriority(GetCurrentThread()) };
                assert_eq!(prio, THREAD_PRIORITY_BELOW_NORMAL);
            }
            ok
        });
        assert!(handle.join().unwrap());
    }

    #[test]
    fn rayon_start_handler_lowers_worker_priority() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .thread_name(|i| format!("restframe-test-worker-{i}"))
            .start_handler(|_| {
                assert!(lower_current_thread_priority());
            })
            .build()
            .expect("build local rayon pool");

        pool.install(|| {
            use rayon::prelude::*;
            let results: Vec<bool> = (0..4)
                .into_par_iter()
                .map(|_| {
                    #[cfg(windows)]
                    {
                        unsafe { GetThreadPriority(GetCurrentThread()) == THREAD_PRIORITY_BELOW_NORMAL }
                    }
                    #[cfg(not(windows))]
                    {
                        true
                    }
                })
                .collect();
            assert!(results.into_iter().all(|ok| ok));
        });
    }
}
