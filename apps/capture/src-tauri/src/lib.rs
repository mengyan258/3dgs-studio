//! 3DGS Capture backend library (offline local store, quality hints, v1 exporter,
//! unified IPC command facade, native plugin capability contract, and optional LAN sender).

pub mod commands;
pub mod exporter;
pub mod guidance;
pub mod lan;
pub mod quality;
pub mod routes;
pub mod store;

#[cfg(target_os = "android")]
mod android;

pub use capture_format;
pub use capture_lan;
pub use tauri_plugin_capture;
