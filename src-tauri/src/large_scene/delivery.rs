use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use super::fusion::{self, SeamReport};
use super::queue_store::{
    find_latest_valid_block_checkpoint, load_ls_persisted_plan, load_ls_queue_snapshot,
    validate_safe_rel_path,
};
use crate::env_detector::{sha256_bytes, sha256_file};
use crate::scene_export::{self, ExportInput, GaussianPly};
use crate::scene_store::{file_error, parent_dir, valid_hash, SceneNode, TempOutput};

const BASELINE: &str = "baseline.ply";
const FUSED: &str = "fused.ply";
const REPORT: &str = "report.json";

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DeliveryReport {
    pub revision_id: String,
    pub run_id: String,
    pub plan_hash: String,
    pub block_hashes: BTreeMap<String, String>,
    pub baseline_points: String,
    pub fused_points: String,
    pub added_points: String,
    pub baseline_sha256: String,
    pub fused_sha256: String,
    pub(super) seams: Vec<SeamReport>,
    pub outside_validation_anchors: usize,
    pub outside_covered: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DeliveryView {
    pub report: DeliveryReport,
    pub baseline_path: PathBuf,
    pub fused_path: PathBuf,
}

pub(super) struct StageDir(PathBuf);

impl StageDir {
    pub(super) fn create(parent: &Path) -> Result<Self, String> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        fs::create_dir_all(parent).map_err(file_error)?;
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".stage-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(file_error(e)),
            }
        }
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for StageDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn revisions(project: &Path) -> PathBuf {
    project.join("large-scene").join("fusion")
}

pub(super) fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    use std::io::Write;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(file_error)?;
    serde_json::to_writer_pretty(&mut file, value).map_err(|e| e.to_string())?;
    file.flush().map_err(file_error)?;
    file.sync_all().map_err(file_error)
}

pub fn read_delivery(project: &Path, revision: &str) -> Result<DeliveryView, String> {
    if !valid_hash(revision) {
        return Err("无效的融合修订号".into());
    }
    let dir = revisions(project).join(revision);
    let report: DeliveryReport =
        serde_json::from_reader(fs::File::open(dir.join(REPORT)).map_err(file_error)?)
            .map_err(|e| format!("融合报告无效：{e}"))?;
    if report.revision_id != revision {
        return Err("融合修订与报告不匹配".into());
    }
    Ok(DeliveryView {
        report,
        baseline_path: dir.join(BASELINE),
        fused_path: dir.join(FUSED),
    })
}

pub fn find_delivery(project: &Path, run_id: &str) -> Result<Option<DeliveryView>, String> {
    let revisions = revisions(project);
    if !revisions.is_dir() {
        return Ok(None);
    }
    let mut found = None;
    for entry in fs::read_dir(revisions).map_err(file_error)? {
        let entry = entry.map_err(file_error)?;
        let name = entry.file_name();
        let Some(revision) = name.to_str().filter(|name| valid_hash(name)) else {
            continue;
        };
        let Ok(view) = read_delivery(project, revision) else {
            continue;
        };
        if view.report.run_id == run_id {
            found = Some(view);
            break;
        }
    }
    Ok(found)
}

pub fn build_delivery(
    project: &Path,
    run_id: &str,
    check: impl Fn() -> Result<(), String>,
) -> Result<DeliveryView, String> {
    let snapshot = load_ls_queue_snapshot(project, run_id)?;
    if snapshot.status != "completed" || snapshot.completed_blocks != snapshot.total_blocks {
        return Err("所有分块训练完成后才能融合".into());
    }
    let plan = load_ls_persisted_plan(project, run_id)?;
    let frozen = project
        .join("models")
        .join(validate_safe_rel_path(&snapshot.version_id)?)
        .join("input-dataset");

    let mut inputs = Vec::with_capacity(plan.blocks.len());
    let mut block_hashes = BTreeMap::new();
    for block in &plan.blocks {
        check()?;
        let source = find_latest_valid_block_checkpoint(
            project,
            run_id,
            &block.block_id,
            &plan.input_hash,
            &plan.plan_hash,
        )
        .filter(|checkpoint| checkpoint.is_final)
        .ok_or_else(|| format!("块 {} 缺少已校验的完成文件", block.block_id))?;
        block_hashes.insert(block.block_id.clone(), source.sha256.clone());
        inputs.push(ExportInput {
            ply: GaussianPly::open(&source.abs_path)?,
            node: SceneNode {
                id: block.block_id.clone(),
                revision_id: source.sha256,
                name: block.block_id.clone(),
                position: block.local_origin.map(|axis| axis as f32),
                rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                scale: 1.0,
                visible: true,
                locked: true,
                crop_local: None,
            },
        });
    }
    let key = serde_json::to_vec(&("ls-fusion-v1", run_id, &plan.plan_hash, &block_hashes))
        .map_err(|e| e.to_string())?;
    let revision_id = sha256_bytes(&key);
    let revisions = revisions(project);
    let target = revisions.join(&revision_id);
    if target.exists() {
        return read_delivery(project, &revision_id);
    }

    let stage = StageDir::create(&revisions)?;
    let selection = fusion::select(&plan, &frozen, &inputs, &check)?;
    let by_id: BTreeMap<_, _> = plan
        .blocks
        .iter()
        .map(|block| (block.block_id.as_str(), block))
        .collect();
    let keep = |node: &SceneNode, position| {
        let block = by_id[node.id.as_str()];
        fusion::core(block).contains(fusion::world(block, position))
    };
    let baseline = scene_export::write_selection(
        &inputs,
        &stage.path().join(BASELINE),
        false,
        0,
        |_, _| check(),
        |node, _, pos| keep(node, pos),
    )?;
    let additions: BTreeMap<&str, std::collections::BTreeSet<usize>> = selection
        .additions
        .iter()
        .fold(BTreeMap::new(), |mut map, (block, row)| {
            map.entry(block.as_str()).or_default().insert(*row);
            map
        });
    let fused = scene_export::write_selection(
        &inputs,
        &stage.path().join(FUSED),
        false,
        0,
        |_, _| check(),
        |node, row, pos| {
            keep(node, pos)
                || additions
                    .get(node.id.as_str())
                    .is_some_and(|rows| rows.contains(&row))
        },
    )?;
    let report = DeliveryReport {
        revision_id: revision_id.clone(),
        run_id: run_id.to_owned(),
        plan_hash: plan.plan_hash,
        block_hashes,
        baseline_points: baseline.point_count.to_string(),
        fused_points: fused.point_count.to_string(),
        added_points: (fused.point_count - baseline.point_count).to_string(),
        baseline_sha256: sha256_file(&baseline.path)?,
        fused_sha256: sha256_file(&fused.path)?,
        seams: selection.seams,
        outside_validation_anchors: selection.outside_validation_anchors,
        outside_covered: selection.outside_covered,
    };
    write_json(&stage.path().join(REPORT), &report)?;
    check()?;
    fs::rename(stage.path(), target).map_err(file_error)?;
    read_delivery(project, &revision_id)
}

pub fn export_delivery(
    project: &Path,
    revision: &str,
    destination: &Path,
    baseline: bool,
    check: impl Fn() -> Result<(), String>,
) -> Result<(), String> {
    use std::io::{Read, Write};
    if !destination
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ply"))
        || destination.exists()
    {
        return Err("请选择一个尚不存在的 .ply 文件".into());
    }
    let view = read_delivery(project, revision)?;
    let (source, expected) = if baseline {
        (view.baseline_path, view.report.baseline_sha256)
    } else {
        (view.fused_path, view.report.fused_sha256)
    };
    let mut input = fs::File::open(source).map_err(file_error)?;
    let mut temp = TempOutput::new(parent_dir(destination)?)?;
    let mut buffer = vec![0; 128 * 1024];
    loop {
        check()?;
        let n = input.read(&mut buffer).map_err(file_error)?;
        if n == 0 {
            break;
        }
        temp.file.write_all(&buffer[..n]).map_err(file_error)?;
    }
    temp.file.sync_all().map_err(file_error)?;
    if sha256_file(temp.path())? != expected {
        return Err("导出校验失败，修订内容已损坏".into());
    }
    check()?;
    temp.publish_new(destination)
}
