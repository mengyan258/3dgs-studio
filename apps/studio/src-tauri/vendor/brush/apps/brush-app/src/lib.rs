#![recursion_limit = "256"]

// Platform-specific modules.
#[cfg(target_os = "android")]
mod android;
#[cfg(target_os = "android")]
mod ui;
