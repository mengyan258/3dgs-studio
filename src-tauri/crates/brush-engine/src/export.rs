use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use brush_render::gaussian_splats::Splats;
use glam::Vec3;

use crate::events::EngineError;

static TMP_PLY_SEQ: AtomicU64 = AtomicU64::new(1);

/// Metadata describing an exported PLY artifact.
#[derive(Debug, Clone)]
pub struct ExportMetadata {
    pub num_splats: u32,
    pub sh_degree: u32,
    pub render_mode: String,
    pub file_size_bytes: u64,
    pub units_per_meter: f32,
    pub up_axis: Option<[f32; 3]>,
    pub gpu_readback_ms: u64,
    pub cpu_encode_write_ms: u64,
}

/// Export `splats` to `target_ply_path` via an atomic temp-file write + validation + rename.
///
/// Rescales coordinates by `units_per_meter` and lets `brush_serde` bake any
/// active `min_scale` floor into the exported scales/opacities.
pub async fn export_splats_to_ply_atomic(
    splats: Splats,
    up_axis: Option<[f32; 3]>,
    units_per_meter: f32,
    target_ply_path: &Path,
) -> Result<ExportMetadata, EngineError> {
    begin_export(splats, up_axis, units_per_meter, target_ply_path)
        .await?
        .await
        .map_err(|err| EngineError::ExportFailed(err.to_string()))?
}

pub(crate) type ExportJob = tokio::task::JoinHandle<Result<ExportMetadata, EngineError>>;

/// Finish GPU readback on the training actor. Only host data goes to the writer.
pub(crate) async fn begin_export(
    splats: Splats,
    up_axis: Option<[f32; 3]>,
    units_per_meter: f32,
    target_ply_path: &Path,
) -> Result<ExportJob, EngineError> {
    let num_splats = splats.num_splats();
    if num_splats == 0 {
        return Err(EngineError::ExportFailed(
            "Model has 0 splats; refusing to export empty PLY".to_string(),
        ));
    }

    let sh_degree = splats.sh_degree();
    let render_mode = if splats.render_mip {
        "mip".to_string()
    } else {
        "default".to_string()
    };

    let scale_factor = if units_per_meter.is_finite() && units_per_meter > 0.0 {
        units_per_meter
    } else {
        1.0
    };

    let scaled_splats = if (scale_factor - 1.0).abs() > f32::EPSILON {
        splats.scaled(scale_factor)
    } else {
        splats
    };

    let readback_start = std::time::Instant::now();
    let snapshot = brush_serde::export::read_ply_snapshot(scaled_splats)
        .await
        .map_err(|e| EngineError::ExportFailed(format!("Failed to read PLY data: {e}")))?;
    let gpu_readback_ms = readback_start.elapsed().as_millis() as u64;
    let path = target_ply_path.to_owned();
    Ok(tokio::task::spawn_blocking(move || {
        let encode_start = std::time::Instant::now();
        let ply_bytes = brush_serde::export::encode_ply_snapshot(snapshot, up_axis.map(Vec3::from_array))
            .map_err(|e| EngineError::ExportFailed(format!("Failed to serialize PLY: {e}")))?;
        validate_ply_bytes(&ply_bytes, num_splats)?;
        write_ply_atomic(&path, &ply_bytes)?;
        let cpu_encode_write_ms = encode_start.elapsed().as_millis() as u64;
        Ok(ExportMetadata {
            num_splats,
            sh_degree,
            render_mode,
            file_size_bytes: ply_bytes.len() as u64,
            units_per_meter: scale_factor,
            up_axis,
            gpu_readback_ms,
            cpu_encode_write_ms,
        })
    }))
}

fn write_ply_atomic(target_ply_path: &Path, ply_bytes: &[u8]) -> Result<(), EngineError> {
    let parent = target_ply_path.parent().ok_or_else(|| {
        EngineError::ExportFailed(format!(
            "Invalid target PLY path without parent: {}",
            target_ply_path.display()
        ))
    })?;
    std::fs::create_dir_all(parent).map_err(|e| {
        EngineError::ExportFailed(format!(
            "Failed to create PLY directory {}: {e}",
            parent.display()
        ))
    })?;

    let seq = TMP_PLY_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".tmp_native_{}_{}.ply", std::process::id(), seq));

    if let Err(e) = std::fs::write(&tmp_path, ply_bytes) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(EngineError::ExportFailed(format!(
            "Failed to write temp PLY {}: {e}",
            tmp_path.display()
        )));
    }

    if let Err(e) = std::fs::rename(&tmp_path, target_ply_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(EngineError::ExportFailed(format!(
            "Failed to finalize PLY {}: {e}",
            target_ply_path.display()
        )));
    }

    Ok(())
}

fn validate_ply_bytes(bytes: &[u8], expected_splats: u32) -> Result<(), EngineError> {
    if bytes.is_empty() {
        return Err(EngineError::ExportFailed("Generated PLY buffer is empty".to_string()));
    }
    let header_end = bytes
        .windows(b"end_header".len())
        .position(|w| w == b"end_header")
        .ok_or_else(|| EngineError::ExportFailed("Generated PLY missing end_header".to_string()))?;
    let header = std::str::from_utf8(&bytes[..header_end])
        .map_err(|_| EngineError::ExportFailed("Generated PLY header is not valid UTF-8".to_string()))?;
    if !header.starts_with("ply") {
        return Err(EngineError::ExportFailed("Generated PLY missing 'ply' magic".to_string()));
    }
    let expected_vertex_line = format!("element vertex {expected_splats}");
    if !header.contains(&expected_vertex_line) {
        return Err(EngineError::ExportFailed(format!(
            "Generated PLY vertex count mismatch (expected '{expected_vertex_line}')"
        )));
    }
    Ok(())
}
