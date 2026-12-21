use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;

use super::delivery::{read_delivery, StageDir};
use super::partition::Bounds3D;
use crate::env_detector::sha256_file;
use crate::scene_export::{self, ExportInput, GaussianPly};
use crate::scene_store::{file_error, SceneNode};

const PREVIEW_POINTS: usize = 16_384;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SeamPreview {
    pub baseline_path: Option<PathBuf>,
    pub fused_path: Option<PathBuf>,
}

pub fn load(project: &Path, revision: &str, index: usize) -> Result<SeamPreview, String> {
    let view = read_delivery(project, revision)?;
    let seam = view.report.seams.get(index).ok_or("接缝不存在")?;
    let root = project
        .join("large-scene")
        .join("seam-previews")
        .join(revision);
    let target = root.join(index.to_string());
    let bounds = Bounds3D {
        min: seam.bounds_min,
        max: seam.bounds_max,
    };
    if !target.is_dir() {
        let stage = StageDir::create(&root)?;
        write_crop(
            view.baseline_path,
            &view.report.baseline_sha256,
            bounds,
            &stage.path().join("baseline.ply"),
        )?;
        write_crop(
            view.fused_path,
            &view.report.fused_sha256,
            bounds,
            &stage.path().join("fused.ply"),
        )?;
        if let Err(e) = fs::rename(stage.path(), &target) {
            if !target.is_dir() {
                return Err(file_error(e));
            }
        }
    }
    let path = |name: &str| {
        let path = target.join(name);
        path.is_file().then_some(path)
    };
    Ok(SeamPreview {
        baseline_path: path("baseline.ply"),
        fused_path: path("fused.ply"),
    })
}

fn write_crop(source: PathBuf, hash: &str, bounds: Bounds3D, dest: &Path) -> Result<(), String> {
    if sha256_file(&source)? != hash {
        return Err("接缝来源 PLY 已损坏".into());
    }
    let ply = GaussianPly::open(&source)?;
    let mut count = 0usize;
    ply.rows(|row| {
        let xyz = [ply.core[0], ply.core[1], ply.core[2]].map(|i| f64::from(row[i]));
        count += usize::from(bounds.contains_closed(xyz));
        Ok(())
    })?;
    if count == 0 {
        return Ok(());
    }
    let step = count.div_ceil(PREVIEW_POINTS);
    let node = SceneNode {
        id: String::new(),
        revision_id: String::new(),
        name: String::new(),
        position: [0.0; 3],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        scale: 1.0,
        visible: true,
        locked: true,
        crop_local: None,
    };
    let mut matched = 0usize;
    scene_export::write_selection(
        &[ExportInput { ply, node }],
        dest,
        true,
        0,
        |_, _| Ok(()),
        |_, _, pos| {
            if !bounds.contains_closed(pos.map(f64::from)) {
                return false;
            }
            let selected = matched % step == 0;
            matched += 1;
            selected
        },
    )?;
    Ok(())
}
