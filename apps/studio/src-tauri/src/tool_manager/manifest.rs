use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

pub const DEFAULT_MANIFEST_JSON: &str = include_str!("default_manifest.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceType {
    DirectUrl,
    GithubReleaseAsset,
    ManualOrSystem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArchiveFormat {
    #[serde(rename = "zip")]
    Zip,
    #[serde(rename = "tar.gz", alias = "tgz")]
    TarGz,
    #[serde(rename = "tar.xz", alias = "txz")]
    TarXz,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolArtifactSpec {
    pub source_type: SourceType,
    pub version: Option<String>,
    pub cuda_version: Option<String>,
    pub minimum_nvidia_driver: Option<String>,
    pub nvidia_driver_branch: Option<u32>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub github_repo: Option<String>,
    #[serde(default)]
    pub asset_pattern: Option<String>,
    #[serde(default)]
    pub asset_exclude_pattern: Option<String>,
    #[serde(default)]
    pub archive: Option<ArchiveFormat>,
    #[serde(default)]
    pub sha256: Option<String>,
    pub executable: String,
    #[serde(default)]
    pub lib_dirs: Vec<String>,
    #[serde(default)]
    pub qt_plugin_dir: Option<String>,
    #[serde(default)]
    pub cleanup_globs: Vec<String>,
    #[serde(default)]
    pub system_binary_names: Vec<String>,
    #[serde(default)]
    pub install_hint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlatformToolEntry {
    pub default_variant: String,
    pub variants: HashMap<String, ToolArtifactSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolManifestEntry {
    pub name: String,
    #[serde(default)]
    pub display_name: String,
    pub version: String,
    pub platforms: HashMap<String, PlatformToolEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolManifest {
    pub schema_version: u32,
    pub tools: Vec<ToolManifestEntry>,
}

impl ToolManifest {
    pub fn load_default() -> Result<Self, String> {
        serde_json::from_str(DEFAULT_MANIFEST_JSON)
            .map_err(|e| format!("解析内置工具清单失败: {e}"))
    }

    pub fn load_with_override(override_path: Option<&Path>) -> Result<Self, String> {
        let mut base = Self::load_default()?;
        if let Some(path) = override_path {
            if path.is_file() {
                let raw = std::fs::read_to_string(path)
                    .map_err(|e| format!("读取本地工具清单失败 ({}): {e}", path.display()))?;
                let custom: ToolManifest = serde_json::from_str(&raw)
                    .map_err(|e| format!("解析本地工具清单失败 ({}): {e}", path.display()))?;
                base.merge_override(custom);
            }
        }
        Ok(base)
    }

    fn merge_override(&mut self, custom: ToolManifest) {
        for entry in custom.tools {
            if let Some(existing) = self.tools.iter_mut().find(|t| t.name == entry.name) {
                if !entry.display_name.is_empty() {
                    existing.display_name = entry.display_name;
                }
                if !entry.version.is_empty() {
                    existing.version = entry.version;
                }
                for (plat_key, plat_entry) in entry.platforms {
                    if let Some(ex_plat) = existing.platforms.get_mut(&plat_key) {
                        if !plat_entry.default_variant.is_empty() {
                            ex_plat.default_variant = plat_entry.default_variant;
                        }
                        for (var_key, var_spec) in plat_entry.variants {
                            ex_plat.variants.insert(var_key, var_spec);
                        }
                    } else {
                        existing.platforms.insert(plat_key, plat_entry);
                    }
                }
            } else {
                self.tools.push(entry);
            }
        }
    }

    pub fn find_tool(&self, name: &str) -> Option<&ToolManifestEntry> {
        self.tools.iter().find(|t| t.name.eq_ignore_ascii_case(name))
    }

    pub fn resolve_variant<'a>(
        &'a self,
        tool_name: &str,
        platform_key: &str,
        requested_variant: Option<&str>,
    ) -> Option<(&'a ToolManifestEntry, &'a str, &'a ToolArtifactSpec)> {
        let tool = self.find_tool(tool_name)?;
        let plat = tool.platforms.get(platform_key)?;
        if let Some(req) = requested_variant {
            return plat.variants.get_key_value(req).map(|(k, v)| (tool, k.as_str(), v));
        }
        plat.variants
            .get_key_value(&plat.default_variant)
            .or_else(|| plat.variants.iter().next())
            .map(|(k, v)| (tool, k.as_str(), v))
    }
}

/// Simple case-insensitive wildcard match supporting `*` and `?`.
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let t: Vec<char> = text.to_ascii_lowercase().chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

pub fn matches_asset(pattern: &str, exclude_pattern: Option<&str>, name: &str) -> bool {
    wildcard_match(pattern, name) && !exclude_pattern.is_some_and(|ex| wildcard_match(ex, name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_manifest_parses_all_target_platforms() {
        let manifest = ToolManifest::load_default().expect("default manifest must parse");
        assert_eq!(manifest.schema_version, 1);
        for tool in ["ffmpeg", "colmap"] {
            for plat in [
                "windows-x86_64",
                "linux-x86_64",
                "macos-x86_64",
                "macos-aarch64",
            ] {
                assert!(
                    manifest.resolve_variant(tool, plat, None).is_some(),
                    "missing {tool} entry for {plat}"
                );
            }
        }
        let (_, var, spec) = manifest
            .resolve_variant("colmap", "windows-x86_64", Some("cuda"))
            .unwrap();
        assert_eq!(var, "cuda");
        assert_eq!(spec.executable, "bin/colmap.exe");
        assert_eq!(spec.version.as_deref(), Some("4.2.1"));
        assert_eq!(spec.cuda_version.as_deref(), Some("13.2"));
        assert_eq!(spec.nvidia_driver_branch, Some(595));
        assert!(spec.sha256.is_some());
    }

    #[test]
    fn wildcard_match_handles_colmap_release_assets() {
        assert!(matches_asset(
            "*windows*cuda*.zip",
            Some("*nocuda*"),
            "colmap-x64-windows-cuda.zip"
        ));
        assert!(!matches_asset(
            "*windows*cuda*.zip",
            Some("*nocuda*"),
            "colmap-x64-windows-nocuda.zip"
        ));
        assert!(matches_asset(
            "*windows*nocuda*.zip",
            None,
            "COLMAP-3.11-windows-nocuda.zip"
        ));
        assert!(wildcard_match("*_test.exe", "sift_test.exe"));
        assert!(!wildcard_match("*_test.exe", "colmap.exe"));
    }
}
