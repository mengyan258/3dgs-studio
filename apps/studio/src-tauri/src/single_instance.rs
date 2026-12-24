use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::Duration;
use tauri::{AppHandle, Manager};

pub fn show_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::net::{TcpListener, TcpStream};
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE};
    use windows_sys::Win32::System::Threading::CreateMutexW;

    pub struct SingleInstanceGuard {
        handle: HANDLE,
        port_file: PathBuf,
        listener: Option<TcpListener>,
    }

    unsafe impl Send for SingleInstanceGuard {}

    impl SingleInstanceGuard {
        pub fn acquire(workbench_dir: PathBuf) -> Option<Self> {
            let _ = std::fs::create_dir_all(&workbench_dir);
            let port_file = workbench_dir.join(".instance_port");
            let name: Vec<u16> = "Local\\3DGS-Studio-SingleInstance\0".encode_utf16().collect();
            let handle = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
            if !handle.is_null() && unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
                notify_existing(&port_file);
                unsafe { CloseHandle(handle) };
                return None;
            }
            let listener = TcpListener::bind("127.0.0.1:0").ok();
            if let Some(ref l) = listener {
                if let Ok(addr) = l.local_addr() {
                    let _ = std::fs::write(&port_file, addr.port().to_string());
                }
            }
            Some(Self {
                handle,
                port_file,
                listener,
            })
        }

        pub fn start_listener(&mut self, app: AppHandle) {
            let Some(listener) = self.listener.take() else {
                return;
            };
            let _ = std::thread::Builder::new()
                .name("single-instance-wake".into())
                .spawn(move || {
                    for stream in listener.incoming().flatten() {
                        let mut s = stream;
                        let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
                        let mut buf = [0u8; 16];
                        if let Ok(n) = s.read(&mut buf) {
                            if std::str::from_utf8(&buf[..n]).is_ok_and(|t| t.contains("SHOW")) {
                                show_main_window(&app);
                            }
                        }
                    }
                });
        }
    }

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.port_file);
            if !self.handle.is_null() {
                unsafe { CloseHandle(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }

    fn notify_existing(port_file: &PathBuf) {
        let Ok(raw) = std::fs::read_to_string(port_file) else {
            return;
        };
        let Ok(port) = raw.trim().parse::<u16>() else {
            return;
        };
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(300)) {
            let _ = stream.write_all(b"SHOW\n");
            let _ = stream.flush();
        }
    }
}

#[cfg(unix)]
mod platform {
    use super::*;
    use std::os::unix::net::{UnixListener, UnixStream};

    pub struct SingleInstanceGuard {
        sock_path: PathBuf,
        listener: Option<UnixListener>,
    }

    impl SingleInstanceGuard {
        pub fn acquire(workbench_dir: PathBuf) -> Option<Self> {
            let _ = std::fs::create_dir_all(&workbench_dir);
            let sock_path = workbench_dir.join(".instance.sock");
            if let Ok(mut stream) = UnixStream::connect(&sock_path) {
                let _ = stream.write_all(b"SHOW\n");
                let _ = stream.flush();
                return None;
            }
            let _ = std::fs::remove_file(&sock_path);
            let listener = UnixListener::bind(&sock_path).ok();
            Some(Self {
                sock_path,
                listener,
            })
        }

        pub fn start_listener(&mut self, app: AppHandle) {
            let Some(listener) = self.listener.take() else {
                return;
            };
            let _ = std::thread::Builder::new()
                .name("single-instance-wake".into())
                .spawn(move || {
                    for stream in listener.incoming().flatten() {
                        let mut s = stream;
                        let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
                        let mut buf = [0u8; 16];
                        if let Ok(n) = s.read(&mut buf) {
                            if std::str::from_utf8(&buf[..n]).is_ok_and(|t| t.contains("SHOW")) {
                                show_main_window(&app);
                            }
                        }
                    }
                });
        }
    }

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.sock_path);
        }
    }
}

pub use platform::SingleInstanceGuard;
