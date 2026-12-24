use super::manifest::{SourceType, ToolArtifactSpec, ToolManifest};
use super::{ResolvedTool, TargetPlatform};
use serde::Serialize;

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColmapGpuDecision {
    pub allowed: bool,
    pub message: String,
    pub recommended_download: Option<ColmapDownload>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColmapDownload {
    pub variant: String,
    pub version: String,
    pub cuda_version: Option<String>,
}

impl ColmapGpuDecision {
    fn new(allowed: bool, message: impl Into<String>) -> Self {
        Self {
            allowed,
            message: message.into(),
            recommended_download: None,
        }
    }
}
const WINDOWS: &str = "windows-x86_64";
// Official 4.2.1 CUDA executable from the pinned Windows archive, also shipped flat in Core.
const BUNDLED_CUDA_EXE_SHA256: &str =
    "9418a14c93d4a5eec5eb33ebf48a917403b5faa7ab5d2232f23e50c206d9e427";

fn version_components(version: &str) -> Option<[u32; 3]> {
    let mut parts = version.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next().map_or(Some(0), |part| part.parse().ok())?;
    parts.next().is_none().then_some([major, minor, patch])
}

fn minimum_driver(spec: &ToolArtifactSpec) -> Option<([u32; 3], String)> {
    if let Some(version) = &spec.minimum_nvidia_driver {
        return Some((version_components(version)?, version.clone()));
    }
    spec.nvidia_driver_branch
        .map(|branch| ([branch, 0, 0], format!("R{branch}")))
}

fn assess(spec: Option<&ToolArtifactSpec>, driver: Option<&str>) -> ColmapGpuDecision {
    let Some((cuda, (minimum, required))) =
        spec.and_then(|spec| Some((spec.cuda_version.as_deref()?, minimum_driver(spec)?)))
    else {
        return ColmapGpuDecision::new(false, "无法确认当前 COLMAP 构建的 CUDA 兼容性。");
    };
    let Some((version, installed)) =
        driver.and_then(|version| Some((version, version_components(version)?)))
    else {
        return ColmapGpuDecision::new(
            false,
            format!("未能检测 NVIDIA 驱动。CUDA {cuda} 构建需要 {required} 或更新驱动。"),
        );
    };
    if installed < minimum {
        return ColmapGpuDecision::new(false, format!("当前 NVIDIA 驱动为 {version}，已安装的 CUDA {cuda} 构建需要 {required} 或更新驱动。"));
    }
    ColmapGpuDecision::new(
        true,
        format!("NVIDIA 驱动 {version} 符合 CUDA {cuda} 构建的驱动要求。"),
    )
}

async fn nvidia_driver() -> Option<String> {
    let mut command = tokio::process::Command::new("nvidia-smi");
    command
        .args([
            "--query-gpu=driver_version",
            "--format=csv,noheader,nounits",
        ])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    command.creation_flags(0x0800_0000);
    let output = tokio::time::timeout(std::time::Duration::from_secs(3), command.output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .find(|line| version_components(line).is_some())
        .map(str::to_owned)
}

fn cuda_variants(manifest: &ToolManifest) -> impl Iterator<Item = (&str, &ToolArtifactSpec)> {
    manifest
        .find_tool("colmap")
        .and_then(|tool| tool.platforms.get(WINDOWS))
        .into_iter()
        .flat_map(|platform| platform.variants.iter())
        .filter(|(key, spec)| {
            key.as_str() != "cpu"
                && !key.is_empty()
                && key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
                && spec.source_type == SourceType::DirectUrl
                && spec
                    .url
                    .as_deref()
                    .is_some_and(|url| !url.trim().is_empty())
                && spec.archive.is_some()
                && spec.sha256.as_deref().is_some_and(|hash| {
                    hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())
                })
                && spec
                    .version
                    .as_deref()
                    .is_some_and(|v| semver::Version::parse(v).is_ok())
                && spec
                    .cuda_version
                    .as_deref()
                    .and_then(version_components)
                    .is_some()
                && minimum_driver(spec).is_some()
        })
        .map(|(key, spec)| (key.as_str(), spec))
}

fn select_cuda_variant<'a>(
    manifest: &'a ToolManifest,
    driver: Option<&str>,
) -> Option<(&'a str, &'a ToolArtifactSpec)> {
    let installed = version_components(driver?)?;
    cuda_variants(manifest)
        .filter(|(_, spec)| minimum_driver(spec).is_some_and(|(minimum, _)| installed >= minimum))
        .max_by_key(|(key, spec)| {
            (
                spec.version
                    .as_deref()
                    .and_then(|v| semver::Version::parse(v).ok()),
                spec.cuda_version.as_deref().and_then(version_components),
                *key,
            )
        })
}

fn unavailable_message(manifest: &ToolManifest, driver: Option<&str>) -> String {
    let Some(driver) = driver else {
        return "未能检测 NVIDIA 驱动，无法选择 CUDA 安装包。".into();
    };
    let minimum = cuda_variants(manifest)
        .filter_map(|(_, spec)| minimum_driver(spec))
        .min_by_key(|(minimum, _)| *minimum);
    match minimum {
        Some((_, required)) => {
            format!("当前 NVIDIA 驱动为 {driver}。如需使用 GPU，请升级到 {required} 或更新版本。")
        }
        None => "当前工具清单没有经过验证的 Windows CUDA 安装包。".into(),
    }
}

pub async fn windows_download(manifest: &ToolManifest) -> (&str, String) {
    let driver = nvidia_driver().await;
    if let Some((variant, spec)) = select_cuda_variant(manifest, driver.as_deref()) {
        return (variant, assess(Some(spec), driver.as_deref()).message);
    }
    ("cpu", unavailable_message(manifest, driver.as_deref()))
}

pub async fn installed(tool: Option<&ResolvedTool>) -> ColmapGpuDecision {
    if TargetPlatform::current() != TargetPlatform::WindowsX86_64 {
        return ColmapGpuDecision::new(true, "");
    }

    let built_in = ToolManifest::load_default().ok();
    let manifest =
        super::load_manifest_for_tools_dir(&crate::env_detector::resolve_writable_tools_root())
            .ok();
    let driver = nvidia_driver().await;
    let driver = driver.as_deref();
    let cpu_installed = tool
        .and_then(|tool| tool.active_record.as_ref())
        .is_some_and(|active| active.variant == "cpu");
    let mut spec = [manifest.as_ref(), built_in.as_ref()]
        .into_iter()
        .flatten()
        .flat_map(cuda_variants)
        .find(|(variant, spec)| {
            tool.and_then(|tool| tool.active_record.as_ref())
                .is_some_and(|active| {
                    active.variant == *variant
                        && spec.version.as_deref() == Some(active.version.as_str())
                        && spec
                            .sha256
                            .as_ref()
                            .zip(active.sha256.as_ref())
                            .is_some_and(|(expected, actual)| expected.eq_ignore_ascii_case(actual))
                })
        })
        .map(|(_, spec)| spec);
    if let Some(tool) = tool.filter(|_| !cpu_installed && spec.is_none()) {
        let path = tool.executable.clone();
        let matches_bundle = tokio::task::spawn_blocking(move || {
            crate::env_detector::sha256_file(&path)
                .ok()
                .is_some_and(|hash| hash.eq_ignore_ascii_case(BUNDLED_CUDA_EXE_SHA256))
        })
        .await
        .unwrap_or(false);
        if matches_bundle {
            spec = built_in.as_ref().and_then(|manifest| {
                manifest
                    .resolve_variant("colmap", WINDOWS, Some("cuda"))
                    .map(|(_, _, spec)| spec)
            });
        }
    }
    let mut decision = if tool.is_none() {
        ColmapGpuDecision::new(false, "尚未安装 COLMAP。")
    } else if cpu_installed {
        ColmapGpuDecision::new(false, "当前安装的是 COLMAP CPU 版。")
    } else {
        assess(spec, driver)
    };
    decision.recommended_download = manifest.as_ref().and_then(|manifest| {
        recommended_download(manifest, driver, cpu_installed, decision.allowed)
    });
    if !decision.allowed {
        if let Some(manifest) = &manifest {
            if let Some((_, spec)) = select_cuda_variant(manifest, driver) {
                if let (Some(version), Some(cuda)) = (&spec.version, &spec.cuda_version) {
                    decision
                        .message
                        .push_str(&format!("当前驱动可使用 COLMAP {version} CUDA {cuda} 版。"));
                }
            } else {
                decision.message.push(' ');
                decision
                    .message
                    .push_str(&unavailable_message(manifest, driver));
            }
        }
    }
    decision
}

fn recommended_download(
    manifest: &ToolManifest,
    driver: Option<&str>,
    cpu_installed: bool,
    gpu_allowed: bool,
) -> Option<ColmapDownload> {
    if gpu_allowed {
        return None;
    }
    if let Some((variant, spec)) = select_cuda_variant(manifest, driver) {
        return Some(ColmapDownload {
            variant: variant.into(),
            version: spec.version.clone()?,
            cuda_version: spec.cuda_version.clone(),
        });
    }
    if cpu_installed {
        return None;
    }
    let (entry, _, spec) = manifest.resolve_variant("colmap", WINDOWS, Some("cpu"))?;
    Some(ColmapDownload {
        variant: "cpu".into(),
        version: spec.version.as_ref().unwrap_or(&entry.version).clone(),
        cuda_version: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_colmap_rejects_gpu_with_the_customer_driver() {
        let manifest = ToolManifest::load_default().unwrap();
        let spec = cuda_variants(&manifest).next().map(|(_, spec)| spec);
        let customer = assess(spec, Some("566.36"));
        assert!(!customer.allowed);
        assert!(customer.message.contains("566.36") && customer.message.contains("13.2"));
        assert!(!assess(spec, Some("590.48")).allowed);
        assert!(!assess(spec, None).allowed);
        assert!(assess(spec, Some("595.59")).allowed);
        assert!(assess(spec, Some("621.14")).allowed);
    }

    #[test]
    fn recommends_a_download_only_when_the_installed_colmap_needs_replacing() {
        let manifest = ToolManifest::load_default().unwrap();
        let recommended = |driver, cpu_installed, gpu_allowed| {
            recommended_download(&manifest, Some(driver), cpu_installed, gpu_allowed)
                .map(|download| (download.variant, download.version))
        };
        assert_eq!(
            recommended("566.36", false, false),
            Some(("cpu".into(), "4.2.1".into()))
        );
        assert_eq!(
            recommended("621.14", true, false),
            Some(("cuda".into(), "4.2.1".into()))
        );
        assert_eq!(recommended("566.36", true, false), None);
        assert_eq!(recommended("621.14", false, true), None);
    }

    #[test]
    fn selects_a_verified_cuda_variant_for_each_driver_range() {
        let mut manifest = ToolManifest::load_default().unwrap();
        let windows = manifest
            .tools
            .iter_mut()
            .find(|tool| tool.name == "colmap")
            .unwrap()
            .platforms
            .get_mut(WINDOWS)
            .unwrap();
        let mut older = windows.variants.get("cuda").unwrap().clone();
        older.cuda_version = Some("12.6.2".into());
        older.minimum_nvidia_driver = Some("560.94".into());
        windows.variants.insert("cuda-12".into(), older);

        let variant = |driver| select_cuda_variant(&manifest, Some(driver)).map(|(key, _)| key);
        assert_eq!(variant("560.93"), None);
        assert_eq!(variant("560.94"), Some("cuda-12"));
        assert_eq!(variant("566.36"), Some("cuda-12"));
        assert_eq!(variant("621.14"), Some("cuda"));

        let download = recommended_download(&manifest, Some("566.36"), false, false).unwrap();
        assert_eq!(download.variant, "cuda-12");
        assert_eq!(download.cuda_version.as_deref(), Some("12.6.2"));
    }
}
