// Process identity and lifecycle. The rest of the harness uses the same operations; only these
// small pieces know how a kernel names, waits for and stops a process.
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::*;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub use macos::*;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::*;
#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub use unix::*;

// Keep a page of stderr from a failed helper: its diagnostic, not a log.
pub(crate) const MAX_ERROR: u64 = 4096;

// A start time counts from boot. A record from another boot must never identify a current pid.
pub fn recorded_start(record: &str) -> Option<u64> {
    let (boot, start) = record.trim().split_once(' ')?;
    (!boot.is_empty() && boot == boot_id()).then(|| start.parse().ok())?
}

// A command running in a process group (a job object on Windows) of its own, ended whole when
// this drops, on cancellation too: the child's kill_on_drop ends only the child, the group the
// helpers it started (ssh, rsync).
pub struct Group {
    pid: u32,
    start: Option<u64>,
}
impl Group {
    // Start `command` in its own group, under supervision. Output: the child and its group.
    pub fn spawn(
        command: &mut tokio::process::Command,
    ) -> std::io::Result<(tokio::process::Child, Self)> {
        group(command);
        let mut child = command.kill_on_drop(true).spawn()?;
        let pid = child
            .id()
            .ok_or_else(|| std::io::Error::other("the command has no process"))?;
        if let Err(error) = attach(pid) {
            let _ = child.start_kill();
            return Err(error);
        }
        Ok((
            child,
            Self {
                pid,
                start: start(pid as i32),
            },
        ))
    }
}
impl Drop for Group {
    fn drop(&mut self) {
        if group_held(self.pid, self.start) {
            kill_group(self.pid, KILL);
        }
        release(self.pid);
    }
}

pub fn exe() -> std::io::Result<std::path::PathBuf> {
    Ok(std::path::PathBuf::from(
        std::env::current_exe()?
            .to_string_lossy()
            .trim_end_matches(" (deleted)"),
    ))
}

// Find the invocation's launcher, not the running image's resolved symlink. A release can
// replace the image or repoint the symlink; callers need the name that survives both.
pub fn launcher() -> Result<std::path::PathBuf, String> {
    let launched = std::env::args_os().next().ok_or("no launcher path")?;
    find_executable(&launched).ok_or_else(|| {
        format!(
            "launcher {} is missing or not executable",
            launched.to_string_lossy()
        )
    })
}

// Resolve an executable name through this process's PATH, or check an explicit path. Keep
// symlinks as named: the path is used again by a future process, after an upgrade may move it.
pub(crate) fn find_executable(name: &std::ffi::OsStr) -> Option<std::path::PathBuf> {
    use std::path::Path;
    let launched = Path::new(name);
    let executable = |path: &Path| {
        if !path.is_file() {
            return false;
        }
        #[cfg(unix)]
        {
            std::ffi::CString::new(path.as_os_str().as_encoded_bytes())
                .is_ok_and(|path| unsafe { libc::access(path.as_ptr(), libc::X_OK) == 0 })
        }
        #[cfg(windows)]
        {
            let extensions =
                std::env::var("PATHEXT").unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into());
            path.extension().is_some_and(|ext| {
                extensions.split(';').any(|allowed| {
                    ext.to_string_lossy()
                        .eq_ignore_ascii_case(allowed.trim_start_matches('.'))
                })
            })
        }
    };
    if launched.components().count() > 1 || launched.is_absolute() {
        return executable(launched).then(|| launched.to_path_buf());
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let path = dir.join(launched);
            if executable(&path) {
                return Some(path);
            }
            #[cfg(windows)]
            if path.extension().is_none() {
                for ext in std::env::var("PATHEXT")
                    .unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into())
                    .split(';')
                {
                    let path = path.with_extension(ext.trim_start_matches('.'));
                    if executable(&path) {
                        return Some(path);
                    }
                }
            }
        }
    }
    None
}

// Console interrupts close runtimes before leaving. TUI input owns Ctrl-C itself, so it asks
// only for termination and hangup; Windows has no Unix hangup and uses the console close event.
pub async fn termination(interrupt: bool) -> u8 {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let (Ok(mut term), Ok(mut hangup)) = (
            signal(SignalKind::terminate()),
            signal(SignalKind::hangup()),
        ) else {
            return std::future::pending().await;
        };
        // Catching SIGINT turns its default (ending the process) off, so it's caught only when asked.
        let mut int = if interrupt {
            signal(SignalKind::interrupt()).ok()
        } else {
            None
        };
        let interrupted = async {
            match int.as_mut() {
                Some(int) => drop(int.recv().await),
                None => std::future::pending().await,
            }
        };
        tokio::select! { _ = term.recv() => 143, _ = hangup.recv() => 129, () = interrupted => 143 }
    }
    #[cfg(windows)]
    {
        use tokio::signal::windows::{ctrl_break, ctrl_close, ctrl_shutdown};
        let (Ok(mut brk), Ok(mut close), Ok(mut shutdown)) =
            (ctrl_break(), ctrl_close(), ctrl_shutdown())
        else {
            return std::future::pending().await;
        };
        tokio::select! { _ = brk.recv() => 143, _ = close.recv() => 143, _ = shutdown.recv() => 143, _ = tokio::signal::ctrl_c(), if interrupt => 143 }
    }
}
