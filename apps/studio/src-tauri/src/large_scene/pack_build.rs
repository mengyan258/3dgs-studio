use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use rusqlite::params;

use super::delivery::{read_delivery, write_json, StageDir};
use super::pack::{
    open_pack, pack_root, RenderNode, ScenePack, ScenePackView, ScenePage, MAX_PAGE_POINTS,
};
use crate::env_detector::{sha256_bytes, sha256_file};
use crate::project_store::{now_iso, open_project_db};
use crate::scene_export::GaussianPly;
use crate::scene_store::file_error;

const GRID: usize = 4;
const PROXY_POINTS: usize = 512;

#[derive(Clone, Copy)]
struct Bounds {
    min: [f64; 3],
    max: [f64; 3],
}

impl Bounds {
    fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    fn include(&mut self, min: [f64; 3], max: [f64; 3]) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(min[i]);
            self.max[i] = self.max[i].max(max[i]);
        }
    }
}

struct NodeDraft {
    id: u32,
    bounds: Bounds,
    proxy: Vec<Vec<u8>>,
}

struct BuildTree<'a> {
    folder: &'a Path,
    names: &'a [(String, usize)],
    reusable_pages: &'a BTreeMap<String, std::path::PathBuf>,
    nodes: Vec<RenderNode>,
}

impl BuildTree<'_> {
    fn node(
        &mut self,
        bounds: Bounds,
        records: &[Vec<u8>],
        children: Vec<u32>,
    ) -> Result<u32, String> {
        let mut header = format!(
            "ply\nformat binary_little_endian 1.0\nelement vertex {}\n",
            records.len()
        );
        for (name, _) in self.names {
            header.push_str(&format!("property float {name}\n"));
        }
        let mut bytes = header.into_bytes();
        bytes.extend_from_slice(b"end_header\n");
        for row in records {
            bytes.extend_from_slice(row);
        }
        let sha256 = sha256_bytes(&bytes);
        let relative_path = format!("pages/{sha256}.ply");
        let destination = self.folder.join(&relative_path);
        if !destination.exists() {
            let reused = self.reusable_pages.get(&sha256).is_some_and(|source| {
                sha256_file(source).is_ok_and(|old| old == sha256)
                    && fs::hard_link(source, &destination).is_ok()
            });
            if !reused {
                let mut file = File::create(destination).map_err(file_error)?;
                file.write_all(&bytes).map_err(file_error)?;
                file.sync_all().map_err(file_error)?;
            }
        }
        let id = u32::try_from(self.nodes.len()).map_err(|_| "场景包节点过多")?;
        let leaf = children.is_empty();
        let extent = (0..3)
            .map(|i| (bounds.max[i] - bounds.min[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        self.nodes.push(RenderNode {
            bounds_min: bounds.min,
            bounds_max: bounds.max,
            level: 0,
            geometric_error: if leaf { 0.0 } else { extent },
            coverage: if leaf { "full" } else { "sampled" }.to_owned(),
            children,
            page: ScenePage {
                sha256,
                relative_path,
                offset: "0".to_owned(),
                length: bytes.len().to_string(),
                encoding: "ply-bin-le".to_owned(),
                point_count: records.len() as u32,
            },
        });
        Ok(id)
    }

    fn combine(&mut self, mut nodes: Vec<NodeDraft>) -> Result<NodeDraft, String> {
        while nodes.len() > 1 {
            let mut parents = Vec::with_capacity(nodes.len().div_ceil(8));
            let mut current = nodes.into_iter();
            loop {
                let group: Vec<_> = current.by_ref().take(8).collect();
                if group.is_empty() {
                    break;
                }
                let mut bounds = Bounds::empty();
                let mut ids = Vec::with_capacity(group.len());
                let quota = PROXY_POINTS / group.len();
                let mut proxy = Vec::new();
                for child in group {
                    ids.push(child.id);
                    bounds.include(child.bounds.min, child.bounds.max);
                    let stride = child.proxy.len().div_ceil(quota).max(1);
                    proxy.extend(child.proxy.into_iter().step_by(stride));
                }
                let id = self.node(bounds, &proxy, ids)?;
                parents.push(NodeDraft { id, bounds, proxy });
            }
            nodes = parents;
        }
        nodes.pop().ok_or_else(|| "场景包没有可写入的顶点".into())
    }

    fn set_levels(&mut self, root: u32) {
        let mut work = vec![(root, 0)];
        while let Some((id, level)) = work.pop() {
            let node = &mut self.nodes[id as usize];
            node.level = level;
            work.extend(node.children.iter().map(|&id| (id, level + 1)));
        }
    }
}

fn tile_for(bounds: Bounds, p: [f64; 3]) -> usize {
    (0..3).fold(0, |tile, i| {
        let fraction = (p[i] - bounds.min[i]) / (bounds.max[i] - bounds.min[i]).max(f64::EPSILON);
        tile * GRID + ((fraction * GRID as f64) as usize).min(GRID - 1)
    })
}

fn make_tiles(
    ply: &GaussianPly,
    fields: &[(String, usize)],
    dir: &Path,
    check: &impl Fn() -> Result<(), String>,
) -> Result<BTreeMap<usize, usize>, String> {
    let mut bounds = Bounds::empty();
    let position = |row: &[f32]| std::array::from_fn(|i| f64::from(row[ply.core[i]]));
    let mut index = 0usize;
    ply.rows(|row| {
        if index % 4096 == 0 {
            check()?;
        }
        let xyz = position(row);
        bounds.include(xyz, xyz);
        index += 1;
        Ok(())
    })?;
    let mut tiles = BTreeMap::<usize, (BufWriter<File>, usize)>::new();
    let mut record = Vec::with_capacity(fields.len() * 4);
    ply.rows(|row| {
        if index % 4096 == 0 {
            check()?;
        }
        let tile = tile_for(bounds, position(row));
        let (writer, count) = match tiles.entry(tile) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => entry.insert((
                BufWriter::new(File::create(dir.join(tile.to_string())).map_err(file_error)?),
                0,
            )),
        };
        record.clear();
        for &(_, col) in fields {
            record.extend_from_slice(&row[col].to_le_bytes());
        }
        writer.write_all(&record).map_err(file_error)?;
        *count += 1;
        index += 1;
        Ok(())
    })?;
    tiles
        .into_iter()
        .map(|(id, (mut writer, count))| {
            writer.flush().map_err(file_error)?;
            Ok((id, count))
        })
        .collect()
}

fn build_tile(
    tree: &mut BuildTree<'_>,
    file: &Path,
    count: usize,
    check: &impl Fn() -> Result<(), String>,
) -> Result<NodeDraft, String> {
    let mut leaves = Vec::with_capacity(count.div_ceil(MAX_PAGE_POINTS as usize));
    let mut input = BufReader::new(File::open(file).map_err(file_error)?);
    let stride = tree.names.len() * 4;
    for start in (0..count).step_by(MAX_PAGE_POINTS as usize) {
        check()?;
        let len = (count - start).min(MAX_PAGE_POINTS as usize);
        let mut records = Vec::with_capacity(len);
        let mut bounds = Bounds::empty();
        for _ in 0..len {
            let mut record = vec![0; stride];
            input.read_exact(&mut record).map_err(file_error)?;
            let col = |i: usize| {
                f64::from(f32::from_le_bytes(
                    record[i * 4..i * 4 + 4].try_into().unwrap(),
                ))
            };
            let p = [col(0), col(1), col(2)];
            let pad = col(3).max(col(4)).max(col(5)).clamp(-30.0, 20.0).exp() * 3.0;
            bounds.include(p.map(|a| a - pad), p.map(|a| a + pad));
            records.push(record);
        }
        let id = tree.node(bounds, &records, Vec::new())?;
        let step = records.len().div_ceil(PROXY_POINTS);
        leaves.push(NodeDraft {
            id,
            bounds,
            proxy: records.into_iter().step_by(step).collect(),
        });
    }
    tree.combine(leaves)
}

pub fn build_pack(
    project: &Path,
    fusion_revision: &str,
    check: impl Fn() -> Result<(), String>,
) -> Result<ScenePackView, String> {
    let delivery = read_delivery(project, fusion_revision)?;
    if sha256_file(&delivery.fused_path)? != delivery.report.fused_sha256 {
        return Err("融合 PLY 校验失败".into());
    }
    let parents = pack_root(project);
    let stage = StageDir::create(&parents)?;
    let tiles_dir = StageDir::create(&parents)?;
    fs::create_dir(stage.path().join("pages")).map_err(file_error)?;
    let ply = GaussianPly::open(&delivery.fused_path)?;
    let names = ply.ordered_fields();
    let reusable_pages = previous_pages(project, &delivery.report.run_id);
    let mut tree = BuildTree {
        folder: stage.path(),
        names: &names,
        reusable_pages: &reusable_pages,
        nodes: Vec::new(),
    };
    let tiles = make_tiles(&ply, &names, tiles_dir.path(), &check)?;
    let spatial_roots: Vec<_> = tiles
        .into_iter()
        .map(|(tile, count)| {
            build_tile(
                &mut tree,
                &tiles_dir.path().join(tile.to_string()),
                count,
                &check,
            )
        })
        .collect::<Result<_, _>>()?;
    let root = tree.combine(spatial_roots)?.id;
    tree.set_levels(root);
    let manifest = ScenePack {
        schema_version: 1,
        asset_type: "large-scene-pack".to_owned(),
        fusion_revision: fusion_revision.to_owned(),
        fusion_hash: delivery.report.fused_sha256,
        sh_degree: ply.info.sh_degree,
        root,
        finest_point_count: ply.info.point_count.to_string(),
        nodes: tree.nodes,
    };
    manifest.validate()?;
    let manifest_path = stage.path().join("manifest.json");
    write_json(&manifest_path, &manifest)?;
    let revision = sha256_file(&manifest_path)?;
    let destination = parents.join(&revision);
    check()?;
    if !destination.exists() {
        fs::rename(stage.path(), &destination).map_err(file_error)?;
    }
    let view = open_pack(project, &revision)?;
    view.manifest.nodes[root as usize].page.read(&destination)?;
    let changed = open_project_db(project)?
        .execute(
            "UPDATE ls_versions SET published_revision_id = ?1, updated_at = ?2
         WHERE version_id = (SELECT version_id FROM ls_parent_runs WHERE run_id = ?3)",
            params![revision, now_iso(), delivery.report.run_id],
        )
        .map_err(|e| format!("场景包已写入，登记发布失败：{e}"))?;
    if changed != 1 {
        return Err("场景包已写入，原始训练版本无法登记".into());
    }
    Ok(view)
}

fn previous_pages(project: &Path, run: &str) -> BTreeMap<String, std::path::PathBuf> {
    use rusqlite::OptionalExtension;
    let Some(run_root) = super::queue_store::validate_safe_rel_path(run).ok() else {
        return BTreeMap::new();
    };
    let source = fs::File::open(
        project
            .join("training")
            .join(run_root)
            .join("retrain-source.json"),
    )
    .ok()
    .and_then(|file| serde_json::from_reader::<_, serde_json::Value>(file).ok());
    let run = source
        .as_ref()
        .and_then(|v| v.get("sourceRunId")?.as_str())
        .unwrap_or(run);
    let revision: Option<String> = open_project_db(project).ok().and_then(|conn| conn.query_row(
        "SELECT v.published_revision_id
         FROM ls_versions v JOIN ls_parent_runs r ON v.version_id = r.version_id WHERE r.run_id = ?1",
        params![run], |row| row.get::<_, Option<String>>(0),
    ).optional().ok().flatten().flatten());
    let Some(revision) = revision else {
        return BTreeMap::new();
    };
    let Ok(view) = open_pack(project, &revision) else {
        return BTreeMap::new();
    };
    let dir = pack_root(project).join(revision);
    view.manifest
        .nodes
        .into_iter()
        .map(|node| (node.page.sha256, dir.join(node.page.relative_path)))
        .collect()
}

#[cfg(test)]
mod tests;
