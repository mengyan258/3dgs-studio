//! CAP-P1-04 / C07 comparison test (manual, ignored by default).
//!
//! Takes a real multi-view image folder (`CAP_F4_IMAGES_DIR`, read-only),
//! imports the same selection into two isolated temporary projects:
//!   A) via the regular image folder path (`import_project_assets`, `copy`)
//!   B) via a `.gsCapture` v1 package (`write_package` -> `import_capture_package`)
//!
//! Compares raw file SHA-256 sets, decoded RGB pixel SHA-256 sets (measuring
//! any byte difference caused by EXIF/APP1/APP13/COM stripping), keep counts,
//! project isolation after disconnecting sources, and optional COLMAP
//! registration counts when `CAP_COLMAP_EXE` is set.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use capture_format::{
    extract_focal_length_px, strip_trailing_after_primary_eoi, write_package, Frame, Limits,
    Manifest, PayloadSource, Session, WriteOptions, SCHEMA_VERSION,
};
use image::GenericImageView;
use sha2::{Digest, Sha256};

use crate::project_store::capture::{import_capture_package, CaptureImportOptions};
use crate::project_store::{
    create_studio_project, get_project_detail, import_project_assets, list_batch_media,
    CreateProjectRequest, ImportAssetsRequest,
};

fn temp_root(label: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "3dgs_cap_p1_04_{label}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn hex(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 0x0f) as usize] as char);
    }
    s
}

fn file_sha256(path: &Path) -> String {
    let bytes = fs::read(path).unwrap();
    hex(&Sha256::digest(&bytes))
}

fn pixel_sha256(path: &Path) -> ((u32, u32), String) {
    let img = image::open(path).unwrap();
    let dims = img.dimensions();
    let rgb = img.to_rgb8();
    (dims, hex(&Sha256::digest(rgb.as_raw())))
}

struct FileMapSource {
    map: BTreeMap<String, PathBuf>,
}

impl PayloadSource for FileMapSource {
    fn open(&mut self, path: &str) -> std::io::Result<Box<dyn std::io::Read + '_>> {
        let p = self
            .map
            .get(path)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, path))?;
        Ok(Box::new(File::open(p)?))
    }
}

fn run_colmap_quick(
    colmap_exe: &Path,
    image_dir: &Path,
    work_dir: &Path,
    focal_prior: Option<(f64, u32, u32)>,
) -> (usize, usize) {
    fs::create_dir_all(work_dir).unwrap();
    let db = work_dir.join("database.db");
    let sparse = work_dir.join("sparse");
    fs::create_dir_all(&sparse).unwrap();

    let mut args = vec![
        "feature_extractor".to_string(),
        "--database_path".to_string(),
        db.to_str().unwrap().to_string(),
        "--image_path".to_string(),
        image_dir.to_str().unwrap().to_string(),
        "--ImageReader.single_camera".to_string(),
        "1".to_string(),
        "--FeatureExtraction.use_gpu".to_string(),
        "1".to_string(),
    ];
    if let Some((f, w, h)) = focal_prior {
        let cx = w as f64 / 2.0;
        let cy = h as f64 / 2.0;
        args.push("--ImageReader.camera_model".to_string());
        args.push("SIMPLE_RADIAL".to_string());
        args.push("--ImageReader.camera_params".to_string());
        args.push(format!("{f:.2},{cx:.1},{cy:.1},0"));
    }

    let status1 = Command::new(colmap_exe)
        .args(&args)
        .status()
        .expect("feature_extractor failed to start");
    assert!(status1.success(), "feature_extractor failed");

    let status2 = Command::new(colmap_exe)
        .args([
            "exhaustive_matcher",
            "--database_path",
            db.to_str().unwrap(),
            "--FeatureMatching.use_gpu",
            "1",
        ])
        .status()
        .expect("exhaustive_matcher failed to start");
    assert!(status2.success(), "exhaustive_matcher failed");

    let status3 = Command::new(colmap_exe)
        .args([
            "mapper",
            "--database_path",
            db.to_str().unwrap(),
            "--image_path",
            image_dir.to_str().unwrap(),
            "--output_path",
            sparse.to_str().unwrap(),
        ])
        .status()
        .expect("mapper failed to start");
    assert!(status3.success(), "mapper failed");

    let model0 = sparse.join("0");
    if !model0.is_dir() {
        return (0, 0);
    }
    let txt_dir = work_dir.join("sparse_txt");
    fs::create_dir_all(&txt_dir).unwrap();
    let status4 = Command::new(colmap_exe)
        .args([
            "model_converter",
            "--input_path",
            model0.to_str().unwrap(),
            "--output_path",
            txt_dir.to_str().unwrap(),
            "--output_type",
            "TXT",
        ])
        .status()
        .expect("model_converter failed to start");
    assert!(status4.success(), "model_converter failed");

    let images_txt = fs::read_to_string(txt_dir.join("images.txt")).unwrap_or_default();
    let registered = images_txt
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .count()
        / 2;
    let points_txt = fs::read_to_string(txt_dir.join("points3D.txt")).unwrap_or_default();
    let points = points_txt
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .count();
    (registered, points)
}

#[test]
#[ignore = "Requires CAP_F4_IMAGES_DIR (and optional CAP_COLMAP_EXE)"]
fn cap_p1_04_dual_import_comparison() {
    let src_dir = PathBuf::from(std::env::var("CAP_F4_IMAGES_DIR").expect("CAP_F4_IMAGES_DIR"));
    let max_images: usize = std::env::var("CAP_F4_MAX_IMAGES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);

    let mut images: Vec<PathBuf> = fs::read_dir(&src_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && matches!(
                    p.extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.to_ascii_lowercase())
                        .as_deref(),
                    Some("jpg" | "jpeg")
                )
        })
        .collect();
    images.sort();
    images.truncate(max_images);
    assert!(images.len() >= 4, "need at least 4 real images");

    let root = temp_root("compare");
    let src_copy = root.join("src_images");
    fs::create_dir_all(&src_copy).unwrap();
    let mut source_map = BTreeMap::new();
    let mut frames = Vec::new();
    let mut raw_src_hashes = BTreeSet::new();
    let mut stripped_trailing_count = 0usize;
    let mut reencoded_orientation_count = 0usize;
    let mut extracted_focal_prior: Option<(f64, u32, u32)> = None;
    for (idx, p) in images.iter().enumerate() {
        let local_copy = src_copy.join(p.file_name().unwrap());
        fs::copy(p, &local_copy).unwrap();
        raw_src_hashes.insert(file_sha256(&local_copy));

        let clean_copy = root.join("pkg_src").join(p.file_name().unwrap());
        fs::create_dir_all(clean_copy.parent().unwrap()).unwrap();
        let raw_bytes = fs::read(&local_copy).unwrap();
        let focal_length_px = extract_focal_length_px(&raw_bytes);
        if extracted_focal_prior.is_none() {
            if let Some(f) = focal_length_px {
                let dims = image::open(&local_copy).unwrap().dimensions();
                extracted_focal_prior = Some((f, dims.0, dims.1));
            }
        }
        if let Some(primary) = strip_trailing_after_primary_eoi(&raw_bytes) {
            if primary.len() < raw_bytes.len() {
                stripped_trailing_count += 1;
            }
            fs::write(&clean_copy, primary).unwrap();
        } else {
            reencoded_orientation_count += 1;
            fs::write(&clean_copy, &raw_bytes).unwrap();
        }

        let frame_id = format!("{:06}", idx + 1);
        let zip_rel = format!("images/s01/{frame_id}.jpg");
        source_map.insert(zip_rel.clone(), clean_copy);
        frames.push(Frame {
            frame_id,
            path: zip_rel,
            t_us: (idx as u64) * 500_000,
            focal_length_px,
            geometry: None,
        });
    }
    println!(
        "[C07] prepared {} images (stripped_trailing_mpf={stripped_trailing_count}, fallback={reencoded_orientation_count}, focal_prior={:?})",
        images.len(),
        extracted_focal_prior
    );

    let pkg_path = root.join("f4_sample.gsCapture");
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        package_id: "pkg_c07_test".to_string(),
        project_id: "proj_c07_test".to_string(),
        project_name: "C07 对照样本".to_string(),
        created_at: "2026-12-22T06:00:00Z".to_string(),
        required_features: vec![],
        sessions: vec![Session {
            session_id: "s01".to_string(),
            frames,
        }],
    };
    let mut payload_src = FileMapSource { map: source_map };
    {
        let mut f = File::create(&pkg_path).unwrap();
        write_package(
            &mut f,
            &manifest,
            &mut payload_src,
            &Limits::DEFAULT,
            WriteOptions::default(),
        )
        .unwrap();
    }

    let proj_a_parent = root.join("proj_a");
    fs::create_dir_all(&proj_a_parent).unwrap();
    let proj_a = create_studio_project(CreateProjectRequest {
        name: "c07_plain".to_string(),
        parent_dir: Some(proj_a_parent.to_string_lossy().to_string()),
        project_type: Some("photo_only".to_string()),
        description: Some("C07 plain image import".to_string()),
    })
    .unwrap();
    let batch_a = import_project_assets(
        ImportAssetsRequest {
            project_dir: proj_a.summary.project_dir.clone(),
            source_type: "images".to_string(),
            import_mode: "copy".to_string(),
            source_path: src_copy.to_string_lossy().to_string(),
            batch_name: Some("plain".to_string()),
        },
        |_| {},
    )
    .unwrap();

    let proj_b_parent = root.join("proj_b");
    fs::create_dir_all(&proj_b_parent).unwrap();
    let proj_b = create_studio_project(CreateProjectRequest {
        name: "c07_capture".to_string(),
        parent_dir: Some(proj_b_parent.to_string_lossy().to_string()),
        project_type: Some("photo_only".to_string()),
        description: Some("C07 capture package import".to_string()),
    })
    .unwrap();
    let res_b = import_capture_package(
        Path::new(&proj_b.summary.project_dir),
        &pkg_path,
        &CaptureImportOptions::default(),
        |_| {},
    )
    .unwrap();
    assert_eq!(res_b.batches.len(), 1);
    let batch_b = &res_b.batches[0];

    // Disconnect source media & package.
    fs::remove_dir_all(&src_copy).unwrap();
    fs::remove_file(&pkg_path).unwrap();

    let media_a = list_batch_media(&proj_a.summary.project_dir, &batch_a.id).unwrap();
    let media_b = list_batch_media(&proj_b.summary.project_dir, &batch_b.id).unwrap();
    assert_eq!(media_a.len(), images.len());
    assert_eq!(media_b.len(), images.len());

    let raw_a: BTreeSet<String> = media_a
        .iter()
        .map(|m| file_sha256(Path::new(&m.file_path)))
        .collect();
    let raw_b: BTreeSet<String> = media_b
        .iter()
        .map(|m| file_sha256(Path::new(&m.file_path)))
        .collect();
    assert_eq!(raw_a, raw_src_hashes, "plain import must keep exact original bytes");

    let px_a: BTreeSet<((u32, u32), String)> = media_a
        .iter()
        .map(|m| pixel_sha256(Path::new(&m.file_path)))
        .collect();
    let px_b: BTreeSet<((u32, u32), String)> = media_b
        .iter()
        .map(|m| pixel_sha256(Path::new(&m.file_path)))
        .collect();
    assert_eq!(
        px_a, px_b,
        "decoded RGB pixels must match exactly across both import paths"
    );

    println!(
        "[C07] images={} raw_hash_exact_match={} pixel_hash_exact_match={}",
        images.len(),
        raw_a == raw_b,
        px_a == px_b
    );

    let detail_a = get_project_detail(&proj_a.summary.project_dir).unwrap();
    let detail_b = get_project_detail(&proj_b.summary.project_dir).unwrap();
    assert_eq!(detail_a.summary.keep_image_count, images.len());
    assert_eq!(detail_b.summary.keep_image_count, images.len());

    if let Ok(colmap_env) = std::env::var("CAP_COLMAP_EXE") {
        let colmap = PathBuf::from(colmap_env);
        if colmap.is_file() {
            let (reg_a, pts_a) = run_colmap_quick(
                &colmap,
                Path::new(&batch_a.local_path),
                &root.join("colmap_a"),
                None,
            );
            let (reg_b, pts_b) = run_colmap_quick(
                &colmap,
                Path::new(&batch_b.local_path),
                &root.join("colmap_b"),
                extracted_focal_prior,
            );
            println!(
                "[C07 COLMAP] plain_registered={reg_a}/{} (pts={pts_a}) capture_registered={reg_b}/{} (pts={pts_b})",
                images.len(),
                images.len()
            );
        }
    }

    let _ = fs::remove_dir_all(&root);
}
