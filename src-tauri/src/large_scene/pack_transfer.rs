use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use super::delivery::StageDir;
use super::pack::{
    open_pack, pack_root, read_limited, ScenePack, ScenePackView, MAX_MANIFEST_BYTES,
};
use crate::env_detector::sha256_bytes;
use crate::scene_store::file_error;

pub(super) fn transfer_pack(
    source: &Path,
    destination_root: &Path,
    check: impl Fn() -> Result<(), String>,
) -> Result<(String, PathBuf), String> {
    use std::io::Write;
    let bytes = read_limited(&source.join("manifest.json"), MAX_MANIFEST_BYTES)?;
    let revision = sha256_bytes(&bytes);
    let manifest: ScenePack =
        serde_json::from_slice(&bytes).map_err(|e| format!("场景包清单无效：{e}"))?;
    manifest.validate()?;
    let target = destination_root.join(&revision);
    if target.exists() {
        if read_limited(&target.join("manifest.json"), MAX_MANIFEST_BYTES)? != bytes {
            return Err("目标目录有同名但不同内容的场景包".into());
        }
        for node in manifest.nodes {
            check()?;
            node.page.read(&target)?;
        }
        return Ok((revision, target));
    }
    let stage = StageDir::create(destination_root)?;
    fs::create_dir(stage.path().join("pages")).map_err(file_error)?;
    let save_file = |path: &Path, bytes: &[u8]| -> Result<(), String> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(file_error)?;
        file.write_all(bytes).map_err(file_error)?;
        file.sync_all().map_err(file_error)
    };
    let mut seen = HashSet::new();
    for node in manifest.nodes {
        check()?;
        if seen.insert(node.page.sha256.clone()) {
            let bytes = node.page.read(source)?;
            save_file(&stage.path().join(&node.page.relative_path), &bytes)?;
        }
    }
    save_file(&stage.path().join("manifest.json"), &bytes)?;
    check()?;
    fs::rename(stage.path(), &target).map_err(file_error)?;
    Ok((revision, target))
}

pub(super) fn import_pack(
    project: &Path,
    source: &Path,
    check: impl Fn() -> Result<(), String>,
) -> Result<ScenePackView, String> {
    let (revision, _) = transfer_pack(source, &pack_root(project), check)?;
    open_pack(project, &revision)
}
