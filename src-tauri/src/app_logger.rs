use chrono::Local;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

const MAX_LOG_BYTES: u64 = 20 * 1024 * 1024;
const KEEP_LOG_FILES: usize = 14;

struct LoggerState {
    dir: PathBuf,
    date_tag: String,
    part: usize,
    bytes: u64,
    file: Option<File>,
}

impl LoggerState {
    fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            date_tag: String::new(),
            part: 0,
            bytes: 0,
            file: None,
        }
    }

    fn file_path(&self, date: &str, part: usize) -> PathBuf {
        if part == 0 {
            self.dir.join(format!("studio-{date}.log"))
        } else {
            self.dir.join(format!("studio-{date}.{part}.log"))
        }
    }

    fn ensure_file(&mut self, date: &str) {
        if self.date_tag != date {
            self.date_tag = date.to_string();
            self.part = 0;
            self.file = None;
            self.bytes = 0;
        }
        if self.file.is_some() && self.bytes < MAX_LOG_BYTES {
            return;
        }
        if self.file.is_some() && self.bytes >= MAX_LOG_BYTES {
            self.part += 1;
            self.file = None;
            self.bytes = 0;
        }
        let _ = fs::create_dir_all(&self.dir);
        loop {
            let candidate = self.file_path(date, self.part);
            let len = fs::metadata(&candidate).map(|m| m.len()).unwrap_or(0);
            if len >= MAX_LOG_BYTES {
                self.part += 1;
                continue;
            }
            if let Ok(file) = OpenOptions::new().create(true).append(true).open(&candidate) {
                self.bytes = len;
                self.file = Some(file);
            }
            break;
        }
    }

    fn write_entry(&mut self, date: &str, stamp: &str, stage: &str, stream: &str, line: &str) {
        self.ensure_file(date);
        let Some(ref mut file) = self.file else {
            return;
        };
        let sanitized = line.replace(['\r', '\n'], " ");
        let formatted = format!("[{stamp}] [{stage}/{stream}] {sanitized}\n");
        if file.write_all(formatted.as_bytes()).is_ok() {
            let _ = file.flush();
            self.bytes += formatted.len() as u64;
        }
    }
}

static LOGGER: OnceLock<Mutex<LoggerState>> = OnceLock::new();
static PANIC_HOOK_SET: OnceLock<()> = OnceLock::new();

pub fn logs_dir() -> PathBuf {
    crate::env_detector::resolve_data_root().join("logs")
}

fn global_logger() -> &'static Mutex<LoggerState> {
    LOGGER.get_or_init(|| Mutex::new(LoggerState::new(logs_dir())))
}

pub fn init(version: &str) {
    let dir = logs_dir();
    let _ = fs::create_dir_all(&dir);
    prune_old_logs(&dir, KEEP_LOG_FILES);
    log_line(
        "studio",
        "system",
        &format!(
            "=== 3DGS Studio v{version} started ({}-{}, data_root={}) ===",
            std::env::consts::OS,
            std::env::consts::ARCH,
            crate::env_detector::resolve_data_root().display()
        ),
    );
    PANIC_HOOK_SET.get_or_init(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let thread = std::thread::current()
                .name()
                .unwrap_or("unnamed")
                .to_string();
            let location = info
                .location()
                .map(|loc| format!("{}:{}:{}", loc.file(), loc.line(), loc.column()))
                .unwrap_or_else(|| "unknown".to_string());
            let payload = info
                .payload()
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| info.payload().downcast_ref::<String>().map(String::as_str))
                .unwrap_or("non-string panic payload");
            log_line(
                "panic",
                "fatal",
                &format!("thread={thread} at {location}: {payload}"),
            );
            previous(info);
        }));
    });
}

pub fn log_line(stage: &str, stream: &str, line: &str) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return;
    }
    let now = Local::now();
    let date = now.format("%Y-%m-%d").to_string();
    let stamp = now.format("%Y-%m-%d %H:%M:%S%.3f").to_string();
    if let Ok(mut guard) = global_logger().lock() {
        guard.write_entry(&date, &stamp, stage, stream, trimmed);
    }
}

fn prune_old_logs(dir: &Path, keep: usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let name = path.file_name()?.to_str()?;
            if !(name.starts_with("studio-") && name.ends_with(".log") && path.is_file()) {
                return None;
            }
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            Some((modified, path))
        })
        .collect();
    if files.len() <= keep {
        return;
    }
    files.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (_, old_path) in files.into_iter().skip(keep) {
        let _ = fs::remove_file(old_path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logger_writes_rolls_and_prunes_old_files() {
        let base = std::env::temp_dir().join(format!("3dgs_logger_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let mut state = LoggerState::new(base.clone());
        state.write_entry("2026-12-18", "2026-12-18 10:00:00.000", "studio", "system", "hello world");
        let log_file = base.join("studio-2026-12-18.log");
        assert!(log_file.is_file());
        let text = fs::read_to_string(&log_file).unwrap();
        assert!(text.contains("[studio/system] hello world"));

        // Create extra daily files and ensure pruning keeps only the requested count.
        for day in 1..=5 {
            let p = base.join(format!("studio-2026-11-{day:02}.log"));
            fs::write(&p, b"old").unwrap();
        }
        prune_old_logs(&base, 3);
        let remaining = fs::read_dir(&base)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("log"))
            .count();
        assert_eq!(remaining, 3);
        let _ = fs::remove_dir_all(&base);
    }
}
