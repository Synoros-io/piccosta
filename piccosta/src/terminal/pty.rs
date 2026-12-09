// The pseudo-terminal a terminal's program runs on. piccosta holds the master end; the program
// gets the other end as its stdin, stdout, stderr and controlling terminal.

#[cfg(unix)]
use super::{INNER_TERM, Output, QUEUE, Report};

// One read takes what a pty holds at once (Linux's pty buffer is 4 KiB a side).
#[cfg(unix)]
const READ_CHUNK: usize = 4096;

#[cfg(unix)]
mod unix {
    use super::{INNER_TERM, Output, QUEUE, READ_CHUNK, Report};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::path::Path;
    use std::sync::Arc;
    use tokio::io::unix::AsyncFd;
    use tokio::sync::mpsc;

    // The program's end of a pty piccosta holds the other end of. Dropping it ends the program:
    // the reader goes, which kills the child it owns, and closing the master hangs up the rest
    // of its session.
    pub struct Pty {
        master: Arc<AsyncFd<OwnedFd>>,
        input: mpsc::Sender<Vec<u8>>,
        tasks: [tokio::task::JoinHandle<()>; 2],
    }

    fn size(rows: u16, cols: u16) -> libc::winsize {
        libc::winsize {
            ws_row: rows,
            ws_col: cols,
            ws_xpixel: 0,
            ws_ypixel: 0,
        }
    }
    fn check(result: libc::c_int) -> std::io::Result<libc::c_int> {
        if result < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(result)
        }
    }

    impl Pty {
        // Input: the program and its arguments, the directory it starts in (None: piccosta's
        // own), environment variables to leave out, the screen's size, the spawn's id and where
        // its output goes. Output: the running program, its session's controlling terminal the
        // pty. Must run inside a tokio runtime, which reads and writes the pty.
        pub fn spawn(
            argv: &[String],
            cwd: Option<&Path>,
            unset: &[&str],
            (rows, cols): (u16, u16),
            id: u64,
            output: mpsc::Sender<Output>,
        ) -> std::io::Result<Self> {
            let (mut master, mut slave, window) = (0, 0, size(rows, cols));
            // The size goes in as a mutable pointer because macOS declares it so; neither system writes it.
            check(unsafe {
                libc::openpty(
                    &mut master,
                    &mut slave,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::from_ref(&window).cast_mut(),
                )
            })?;
            let (master, slave) =
                unsafe { (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave)) };
            // The program must not inherit piccosta's end, and reads of it must never block the UI.
            check(unsafe { libc::fcntl(master.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) })?;
            check(unsafe { libc::fcntl(master.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) })?;
            let mut command = tokio::process::Command::new(&argv[0]);
            // vt100 draws 24-bit colour, so programs that check COLORTERM may use it.
            command
                .args(&argv[1..])
                .env("TERM", INNER_TERM)
                .env("COLORTERM", "truecolor")
                .stdin(slave.try_clone()?)
                .stdout(slave.try_clone()?)
                .stderr(slave)
                .kill_on_drop(true);
            for name in unset {
                command.env_remove(name);
            }
            if let Some(cwd) = cwd.filter(|cwd| cwd.is_dir()) {
                command.current_dir(cwd);
            }
            // A session of its own with the pty as its terminal, so the kernel hangs the program
            // up when piccosta's end closes, however piccosta ends.
            unsafe {
                command.pre_exec(|| {
                    check(libc::setsid())?;
                    check(libc::ioctl(0, libc::TIOCSCTTY as _, 0)).map(drop)
                })
            };
            let child = command.spawn()?;
            // Its copies of the program's end go with it; once the program exits, reading fails.
            drop(command);
            // The master stays owned by this AsyncFd, unreplaced, until it's dropped.
            let master = Arc::new(unsafe { AsyncFd::register(master) }?);
            let (input, typed) = mpsc::channel(QUEUE);
            Ok(Self {
                tasks: [
                    tokio::spawn(read(master.clone(), child, id, output)),
                    tokio::spawn(write(master.clone(), typed)),
                ],
                master,
                input,
            })
        }

        // Keys and pastes wait their turn for the pty; one more than the queue holds is dropped.
        pub fn send(&self, bytes: Vec<u8>) {
            if !bytes.is_empty() {
                let _ = self.input.try_send(bytes);
            }
        }
        // The kernel tells the program its new size (SIGWINCH).
        pub fn resize(&self, rows: u16, cols: u16) {
            unsafe {
                libc::ioctl(
                    self.master.as_raw_fd(),
                    libc::TIOCSWINSZ as _,
                    &size(rows, cols),
                )
            };
        }
    }

    impl Drop for Pty {
        fn drop(&mut self) {
            self.tasks.iter().for_each(|task| task.abort());
        }
    }

    // Everything the program prints, until every copy of its end is closed (EIO, or 0), then how
    // it exited.
    async fn read(
        master: Arc<AsyncFd<OwnedFd>>,
        mut child: tokio::process::Child,
        id: u64,
        output: mpsc::Sender<Output>,
    ) {
        let mut buffer = vec![0u8; READ_CHUNK];
        loop {
            let Ok(mut ready) = master.readable().await else {
                break;
            };
            match ready.try_io(|fd| {
                check(unsafe {
                    libc::read(fd.as_raw_fd(), buffer.as_mut_ptr().cast(), buffer.len())
                } as libc::c_int)
            }) {
                Ok(Ok(0)) | Ok(Err(_)) => break,
                Ok(Ok(count)) => {
                    if output
                        .send((id, Report::Bytes(buffer[..count as usize].to_vec())))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                Err(_would_block) => continue,
            }
        }
        let code = child.wait().await.ok().and_then(|status| status.code());
        let _ = output.send((id, Report::Ended(code))).await;
    }

    // What the user typed, waiting whenever the pty is full (a big paste).
    async fn write(master: Arc<AsyncFd<OwnedFd>>, mut typed: mpsc::Receiver<Vec<u8>>) {
        while let Some(bytes) = typed.recv().await {
            let mut rest = &bytes[..];
            while !rest.is_empty() {
                let Ok(mut ready) = master.writable().await else {
                    return;
                };
                match ready.try_io(|fd| {
                    check(
                        unsafe { libc::write(fd.as_raw_fd(), rest.as_ptr().cast(), rest.len()) }
                            as libc::c_int,
                    )
                }) {
                    Ok(Ok(written)) => rest = &rest[written as usize..],
                    Ok(Err(_)) => return,
                    Err(_would_block) => continue,
                }
            }
        }
    }
}
#[cfg(unix)]
pub use unix::Pty;

// Windows has no pty here yet: the terminal says so instead of opening.
#[cfg(not(unix))]
pub struct Pty;
#[cfg(not(unix))]
impl Pty {
    pub fn spawn(
        _: &[String],
        _: Option<&std::path::Path>,
        _: &[&str],
        _: (u16, u16),
        _: u64,
        _: tokio::sync::mpsc::Sender<super::Output>,
    ) -> std::io::Result<Self> {
        Err(std::io::Error::other("terminals need a Unix pty"))
    }
    pub fn send(&self, _: Vec<u8>) {}
    pub fn resize(&self, _: u16, _: u16) {}
}
