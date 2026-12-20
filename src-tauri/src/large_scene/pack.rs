use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::env_detector::sha256_bytes;
use crate::scene_store::{file_error, valid_hash};

pub(super) const MAX_PAGE_POINTS: u32 = 4096;
pub(super) const MAX_PAGE_BYTES: usize = 1024 * 1024;
pub(super) const MAX_MANIFEST_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScenePage {
    pub sha256: String,
    pub relative_path: String,
    pub offset: String,
    pub length: String,
    pub encoding: String,
    pub point_count: u32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderNode {
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
    pub level: u32,
    pub geometric_error: f64,
    pub coverage: String,
    pub children: Vec<u32>,
    pub page: ScenePage,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScenePack {
    pub schema_version: u32,
    pub asset_type: String,
    pub fusion_revision: String,
    pub fusion_hash: String,
    pub sh_degree: usize,
    pub root: u32,
    pub finest_point_count: String,
    pub nodes: Vec<RenderNode>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScenePackView {
    pub revision_id: String,
    pub manifest: ScenePack,
}

pub(super) fn pack_root(project: &Path) -> PathBuf {
    project.join("large-scene").join("packs")
}

pub fn open_pack(project: &Path, revision: &str) -> Result<ScenePackView, String> {
    if !valid_hash(revision) {
        return Err("场景包修订编号无效".into());
    }
    let path = pack_root(project).join(revision).join("manifest.json");
    let bytes = read_limited(&path, MAX_MANIFEST_BYTES)?;
    if sha256_bytes(&bytes) != revision {
        return Err("场景包清单校验失败".into());
    }
    let manifest: ScenePack =
        serde_json::from_slice(&bytes).map_err(|e| format!("场景包清单无效：{e}"))?;
    manifest.validate()?;
    Ok(ScenePackView {
        revision_id: revision.to_owned(),
        manifest,
    })
}

pub(super) fn read_limited(path: &Path, max: usize) -> Result<Vec<u8>, String> {
    let file = fs::File::open(path).map_err(file_error)?;
    let mut bytes = Vec::new();
    file.take((max + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(file_error)?;
    if bytes.len() > max {
        return Err("文件超出场景包大小限制".into());
    }
    Ok(bytes)
}

impl ScenePack {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1
            || self.asset_type != "large-scene-pack"
            || self.sh_degree > 3
            || !valid_hash(&self.fusion_revision)
            || !valid_hash(&self.fusion_hash)
        {
            return Err("场景包类型或版本不受支持".into());
        }
        let mut seen = HashSet::new();
        let mut stack = vec![(self.root, None::<u32>)];
        let mut points = 0u64;
        while let Some((id, parent)) = stack.pop() {
            let node = self.nodes.get(id as usize).ok_or("场景包节点引用越界")?;
            if !seen.insert(id) || node.children.len() > 8 || node.level > 32 {
                return Err("场景包节点重复、成环或层级过深".into());
            }
            if let Some(parent) = parent {
                let parent = &self.nodes[parent as usize];
                if node.level != parent.level + 1
                    || (0..3).any(|axis| {
                        node.bounds_min[axis] < parent.bounds_min[axis]
                            || node.bounds_max[axis] > parent.bounds_max[axis]
                    })
                {
                    return Err("场景包子节点超出父节点范围".into());
                }
            } else if node.level != 0 {
                return Err("场景包根层级无效".into());
            }
            if (0..3).any(|axis| {
                !node.bounds_min[axis].is_finite()
                    || !node.bounds_max[axis].is_finite()
                    || node.bounds_min[axis] > node.bounds_max[axis]
            }) || !node.geometric_error.is_finite()
                || node.geometric_error < 0.0
            {
                return Err("场景包节点包围盒或误差无效".into());
            }
            node.page.checked_length()?;
            if node.children.is_empty() {
                points = points
                    .checked_add(u64::from(node.page.point_count))
                    .ok_or("场景包点数溢出")?;
            }
            stack.extend(node.children.iter().map(|&child| (child, Some(id))));
        }
        if seen.len() != self.nodes.len() || points.to_string() != self.finest_point_count {
            return Err("场景包有游离节点或叶页点数不一致".into());
        }
        Ok(())
    }
}

impl ScenePage {
    pub(super) fn checked_length(&self) -> Result<usize, String> {
        let length: usize = self.length.parse().map_err(|_| "页长度无效")?;
        if self.offset != "0"
            || !valid_hash(&self.sha256)
            || self.relative_path != format!("pages/{}.ply", self.sha256)
            || self.encoding != "ply-bin-le"
            || length == 0
            || length > MAX_PAGE_BYTES
            || !(1..=MAX_PAGE_POINTS).contains(&self.point_count)
        {
            return Err("场景页路径、范围或编码无效".into());
        }
        Ok(length)
    }

    pub(super) fn read(&self, folder: &Path) -> Result<Vec<u8>, String> {
        let length = self.checked_length()?;
        let path = folder.join("pages").join(format!("{}.ply", self.sha256));
        let root = fs::canonicalize(folder).map_err(file_error)?;
        let path = fs::canonicalize(path).map_err(file_error)?;
        if !path.starts_with(root) {
            return Err("场景页解析到了包目录之外".into());
        }
        let bytes = read_limited(&path, length)?;
        if bytes.len() != length || sha256_bytes(&bytes) != self.sha256 {
            return Err("场景页长度或内容校验失败".into());
        }
        Ok(bytes)
    }
}

pub fn read_page(project: &Path, revision: &str, node: u32) -> Result<Vec<u8>, String> {
    let view = open_pack(project, revision)?;
    view.manifest
        .nodes
        .get(node as usize)
        .ok_or("场景页节点不存在")?
        .page
        .read(&pack_root(project).join(revision))
}
