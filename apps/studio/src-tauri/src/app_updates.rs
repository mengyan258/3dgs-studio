use crate::process_manager::ProcessManager;
use semver::Version;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tauri::utils::{config::BundleType, platform::bundle_type};
use tauri::AppHandle;
#[cfg(target_os = "linux")]
use tauri::Manager;
use tauri_plugin_updater::UpdaterExt;

const LATEST_RELEASE_API: &str =
    "https://api.github.com/repos/mengyan258/3dgs-studio/releases/latest";
const RELEASES_URL: &str = "https://github.com/mengyan258/3dgs-studio/releases";
const UPDATE_STAGE: &str = "app-update";

#[derive(Deserialize)]
struct GithubRelease {
    tag_name: String,
    draft: bool,
    prerelease: bool,
    assets: Vec<GithubReleaseAsset>,
}

#[derive(Deserialize)]
struct GithubReleaseAsset {
    name: String,
}

#[derive(Serialize)]
#[serde(
    tag = "status",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum AppUpdateStatus {
    NoRelease,
    Current,
    Available {
        version: String,
        release_url: String,
        can_install: bool,
    },
}

fn can_install(app: &AppHandle) -> bool {
    let has_key = app
        .config()
        .plugins
        .0
        .get("updater")
        .and_then(|updater| updater.get("pubkey"))
        .and_then(|key| key.as_str())
        .is_some_and(|key| !key.trim().is_empty());
    let supported_bundle = match bundle_type() {
        Some(BundleType::AppImage) => {
            #[cfg(target_os = "linux")]
            {
                app.env().appimage.is_some()
            }
            #[cfg(not(target_os = "linux"))]
            {
                false
            }
        }
        Some(BundleType::Deb | BundleType::App | BundleType::Nsis) => true,
        _ => false,
    };
    has_key && supported_bundle
}

pub fn check(app: &AppHandle) -> Result<AppUpdateStatus, String> {
    let agent = ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(12)))
            .build(),
    );
    let response = agent
        .get(LATEST_RELEASE_API)
        .header("User-Agent", "3DGS-Studio")
        .header("Accept", "application/vnd.github+json")
        .call();
    let mut response = match response {
        Ok(response) => response,
        Err(ureq::Error::StatusCode(404)) => return Ok(AppUpdateStatus::NoRelease),
        Err(err) => return Err(format!("无法查询 GitHub Release：{err}")),
    };
    let release: GithubRelease = serde_json::from_reader(
        response
            .body_mut()
            .with_config()
            .limit(1024 * 1024)
            .reader(),
    )
    .map_err(|err| format!("无法读取 GitHub Release：{err}"))?;
    classify_release(release, &app.package_info().version, can_install(app))
}

fn classify_release(
    release: GithubRelease,
    current_version: &Version,
    supports_in_app_install: bool,
) -> Result<AppUpdateStatus, String> {
    if release.draft || release.prerelease {
        return Ok(AppUpdateStatus::NoRelease);
    }
    // Only present a published stable version. The parsed version also bounds the tag URL.
    let version = Version::parse(
        release
            .tag_name
            .strip_prefix('v')
            .unwrap_or(&release.tag_name),
    )
    .map_err(|_| "GitHub Release 的版本号格式无效".to_string())?;
    if !version.pre.is_empty() {
        return Ok(AppUpdateStatus::NoRelease);
    }
    if !version.cmp_precedence(current_version).is_gt() {
        return Ok(AppUpdateStatus::Current);
    }
    Ok(AppUpdateStatus::Available {
        version: version.to_string(),
        release_url: format!("{RELEASES_URL}/tag/{}", release.tag_name),
        can_install: supports_in_app_install
            && release
                .assets
                .iter()
                .any(|asset| asset.name == "latest.json"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release(tag_name: &str, assets: &[&str]) -> GithubRelease {
        GithubRelease {
            tag_name: tag_name.to_string(),
            draft: false,
            prerelease: false,
            assets: assets
                .iter()
                .map(|name| GithubReleaseAsset {
                    name: name.to_string(),
                })
                .collect(),
        }
    }

    #[test]
    fn latest_release_requires_a_newer_stable_version() {
        let current = Version::new(0, 2, 9);
        for tag in ["v0.2.8", "v0.2.9", "v0.2.9+rebuilt"] {
            assert!(matches!(
                classify_release(release(tag, &[]), &current, true),
                Ok(AppUpdateStatus::Current)
            ));
        }
        assert!(matches!(
            classify_release(release("v0.2.10-rc.1", &[]), &current, true),
            Ok(AppUpdateStatus::NoRelease)
        ));
        assert!(classify_release(release("nightly/main", &[]), &current, true).is_err());
    }

    #[test]
    fn release_without_manifest_or_supported_bundle_offers_manual_download() {
        let current = Version::new(0, 2, 9);
        for (asset, supported, expected) in [
            ("latest.json", true, true),
            ("installer", true, false),
            ("latest.json", false, false),
        ] {
            let result =
                classify_release(release("v0.2.10", &[asset]), &current, supported).unwrap();
            assert!(
                matches!(result, AppUpdateStatus::Available { version, can_install, .. } if version == "0.2.10" && can_install == expected)
            );
        }
    }
}

pub async fn install(app: &AppHandle, pm: &ProcessManager, version: &str) -> Result<(), String> {
    if !can_install(app) {
        return Err("此安装包请通过 GitHub Releases 下载新版".to_string());
    }
    pm.reserve_external_slot(UPDATE_STAGE, None, None, None)
        .await?;
    let result = async {
        let updater = app
            .updater_builder()
            .timeout(Duration::from_secs(15))
            .build()
            .map_err(|err| err.to_string())?;
        let mut update = updater
            .check()
            .await
            .map_err(|err| err.to_string())?
            .filter(|update| update.version == version)
            .ok_or_else(|| "可用的更新已变化，请重新检查更新".to_string())?;
        update.timeout = Some(Duration::from_secs(600));
        update
            .download_and_install(|_, _| {}, || {})
            .await
            .map_err(|err| format!("无法安装更新：{err}"))?;
        app.restart();
    }
    .await;
    pm.release_slot_if_matching(UPDATE_STAGE, None).await;
    result
}
