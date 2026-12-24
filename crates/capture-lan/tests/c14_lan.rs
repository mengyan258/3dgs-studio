use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use capture_format::{write_package, Frame, Limits, Manifest, Session, WriteOptions};
use capture_lan::{accept_one_transfer, open_receiver, send_package, LanError, PairingOffer};
use image::{ImageBuffer, Rgb};

fn temp_dir(label: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "3dgs_capture_lan_{label}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_sample_package(path: &PathBuf, pkg_id: &str) {
    let mut payloads = BTreeMap::new();
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(256, 256, |x, y| {
        Rgb([(x % 256) as u8, (y % 256) as u8, ((x ^ y) % 256) as u8])
    });
    let mut jpg = Vec::new();
    img.write_to(
        &mut std::io::Cursor::new(&mut jpg),
        image::ImageFormat::Jpeg,
    )
    .unwrap();
    payloads.insert("images/s01/000001.jpg".to_string(), jpg);

    let manifest = Manifest {
        schema_version: 1,
        package_id: pkg_id.to_string(),
        project_id: "proj_lan_test".to_string(),
        project_name: "局域网测试".to_string(),
        created_at: "2026-12-22T06:00:00Z".to_string(),
        required_features: vec![],
        sessions: vec![Session {
            session_id: "s01".to_string(),
            frames: vec![Frame {
                frame_id: "000001".to_string(),
                path: "images/s01/000001.jpg".to_string(),
                t_us: 0,
                focal_length_px: None,
                geometry: None,
            }],
        }],
    };
    let mut file = File::create(path).unwrap();
    write_package(
        &mut file,
        &manifest,
        &mut payloads,
        &Limits::DEFAULT,
        WriteOptions::default(),
    )
    .unwrap();
}

#[test]
fn c14_happy_path_duplicate_skip_and_qr_roundtrip() {
    let dir = temp_dir("happy");
    let pkg_path = dir.join("sample.gsCapture");
    make_sample_package(&pkg_path, "pkg_lan_01");
    let recv_dir = dir.join("recv");

    let (listener, handle) = open_receiver("127.0.0.1:0", "Desktop-A", &recv_dir, 60).unwrap();
    let qr = handle.offer.to_qr_json().unwrap();
    let parsed = PairingOffer::from_qr_json(&qr).unwrap();
    assert_eq!(parsed, handle.offer);

    let addr = format!("127.0.0.1:{}", parsed.port);
    let pkg_for_tx = pkg_path.clone();
    let code = parsed.short_code.clone();
    let tx = thread::spawn(move || {
        send_package(
            &addr,
            &parsed,
            &code,
            "phone-1",
            "Phone A",
            &pkg_for_tx,
            "pkg_lan_01",
            "proj_lan_test",
            "局域网测试",
            None,
        )
    });

    let got = accept_one_transfer(&listener, &handle, &recv_dir, &Limits::DEFAULT, |prop| {
        assert_eq!(prop.sender_name, "Phone A");
        Ok(())
    })
    .unwrap();
    assert!(!got.duplicate_skipped);
    assert_eq!(got.verified_package.manifest.package_id, "pkg_lan_01");
    let (sent, dup) = tx.join().unwrap().unwrap();
    assert!(!dup);
    assert_eq!(sent, fs::metadata(&pkg_path).unwrap().len());

    // Resend same package -> skipped cleanly without overwriting.
    let parsed2 = handle.offer.clone();
    let addr2 = format!("127.0.0.1:{}", parsed2.port);
    let pkg_for_tx2 = pkg_path.clone();
    let code2 = parsed2.short_code.clone();
    let tx2 = thread::spawn(move || {
        send_package(
            &addr2,
            &parsed2,
            &code2,
            "phone-1",
            "Phone A",
            &pkg_for_tx2,
            "pkg_lan_01",
            "proj_lan_test",
            "局域网测试",
            None,
        )
    });
    let got2 = accept_one_transfer(&listener, &handle, &recv_dir, &Limits::DEFAULT, |_| Ok(()))
        .unwrap();
    assert!(got2.duplicate_skipped);
    let (_, dup2) = tx2.join().unwrap().unwrap();
    assert!(dup2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn c14_reject_wrong_code_expired_and_revoked() {
    let dir = temp_dir("reject");
    let pkg_path = dir.join("sample.gsCapture");
    make_sample_package(&pkg_path, "pkg_lan_02");
    let recv_dir = dir.join("recv");

    // 1. Wrong short code.
    let (listener, handle) = open_receiver("127.0.0.1:0", "Desktop-A", &recv_dir, 60).unwrap();
    let offer = handle.offer.clone();
    let addr = format!("127.0.0.1:{}", offer.port);
    let p = pkg_path.clone();
    let tx = thread::spawn(move || {
        send_package(
            &addr,
            &offer,
            "000000",
            "phone-1",
            "Phone A",
            &p,
            "pkg_lan_02",
            "proj_lan_test",
            "局域网测试",
            None,
        )
    });
    let rx_err = accept_one_transfer(&listener, &handle, &recv_dir, &Limits::DEFAULT, |_| Ok(()))
        .unwrap_err();
    assert!(matches!(rx_err, LanError::WrongCode | LanError::Rejected(_)));
    assert!(tx.join().unwrap().is_err());

    // 2. Receiver user explicitly rejects.
    let offer = handle.offer.clone();
    let addr = format!("127.0.0.1:{}", offer.port);
    let p = pkg_path.clone();
    let code = offer.short_code.clone();
    let tx = thread::spawn(move || {
        send_package(
            &addr,
            &offer,
            &code,
            "phone-1",
            "Phone A",
            &p,
            "pkg_lan_02",
            "proj_lan_test",
            "局域网测试",
            None,
        )
    });
    let rx_err = accept_one_transfer(&listener, &handle, &recv_dir, &Limits::DEFAULT, |_| {
        Err("用户拒绝接收".to_string())
    })
    .unwrap_err();
    assert!(matches!(rx_err, LanError::Rejected(_)));
    assert!(tx.join().unwrap().is_err());

    // 3. Revoked offer blocks further transfers.
    handle.revoke();
    let rx_err = accept_one_transfer(&listener, &handle, &recv_dir, &Limits::DEFAULT, |_| Ok(()))
        .unwrap_err();
    assert_eq!(rx_err, LanError::Revoked);

    // 4. Expired offer rejected before accepting.
    let (listener_exp, handle_exp) =
        open_receiver("127.0.0.1:0", "Desktop-A", &recv_dir, 0).unwrap();
    let err =
        accept_one_transfer(&listener_exp, &handle_exp, &recv_dir, &Limits::DEFAULT, |_| Ok(()))
            .unwrap_err();
    assert_eq!(err, LanError::Expired);

    assert_eq!(fs::read_dir(&recv_dir).unwrap().count(), 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn c14_resume_after_disconnect_and_block_wrong_device() {
    let dir = temp_dir("resume");
    let pkg_path = dir.join("sample.gsCapture");
    make_sample_package(&pkg_path, "pkg_lan_03");
    let recv_dir = dir.join("recv");

    let (listener, handle) = open_receiver("127.0.0.1:0", "Desktop-A", &recv_dir, 60).unwrap();
    let offer = handle.offer.clone();
    let addr = format!("127.0.0.1:{}", offer.port);
    let p = pkg_path.clone();
    let code = offer.short_code.clone();

    // First attempt stops after 1024 bytes.
    let tx1 = thread::spawn(move || {
        send_package(
            &addr,
            &offer,
            &code,
            "phone-1",
            "Phone A",
            &p,
            "pkg_lan_03",
            "proj_lan_test",
            "局域网测试",
            Some(1024),
        )
    });
    assert!(accept_one_transfer(&listener, &handle, &recv_dir, &Limits::DEFAULT, |_| Ok(()))
        .is_err());
    assert!(tx1.join().unwrap().is_err());

    // A different device trying to hijack the partial transfer is refused.
    let offer2 = handle.offer.clone();
    let addr2 = format!("127.0.0.1:{}", offer2.port);
    let p2 = pkg_path.clone();
    let code2 = offer2.short_code.clone();
    let tx_other = thread::spawn(move || {
        send_package(
            &addr2,
            &offer2,
            &code2,
            "phone-2",
            "Phone B",
            &p2,
            "pkg_lan_03",
            "proj_lan_test",
            "局域网测试",
            None,
        )
    });
    let hijack_err =
        accept_one_transfer(&listener, &handle, &recv_dir, &Limits::DEFAULT, |_| Ok(()))
            .unwrap_err();
    assert_eq!(hijack_err, LanError::WrongDevice);
    let _ = tx_other.join();

    // Same device resumes cleanly to completion.
    let offer3 = handle.offer.clone();
    let addr3 = format!("127.0.0.1:{}", offer3.port);
    let p3 = pkg_path.clone();
    let code3 = offer3.short_code.clone();
    let tx3 = thread::spawn(move || {
        send_package(
            &addr3,
            &offer3,
            &code3,
            "phone-1",
            "Phone A",
            &p3,
            "pkg_lan_03",
            "proj_lan_test",
            "局域网测试",
            None,
        )
    });
    let got = accept_one_transfer(&listener, &handle, &recv_dir, &Limits::DEFAULT, |_| Ok(()))
        .unwrap();
    assert!(!got.duplicate_skipped);
    assert!(got.path.is_file());
    let (total, dup) = tx3.join().unwrap().unwrap();
    assert!(!dup);
    assert_eq!(total, fs::metadata(&pkg_path).unwrap().len());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn c14_tampered_frame_is_rejected() {
    let dir = temp_dir("tamper");
    let recv_dir = dir.join("recv");
    let (listener, handle) = open_receiver("127.0.0.1:0", "Desktop-A", &recv_dir, 60).unwrap();
    let offer = handle.offer.clone();
    let addr = format!("127.0.0.1:{}", offer.port);

    let tx = thread::spawn(move || {
        let mut s = TcpStream::connect(&addr).unwrap();
        let hello = serde_json::json!({
            "version": 1,
            "sessionToken": offer.session_token,
            "clientPublicKeyHex": "00".repeat(32)
        });
        let raw = serde_json::to_vec(&hello).unwrap();
        s.write_all(&(raw.len() as u32).to_be_bytes()).unwrap();
        s.write_all(&raw).unwrap();
        // Read server hello, then send garbage ciphertext.
        let mut hdr = [0u8; 4];
        if s.read_exact(&mut hdr).is_ok() {
            let len = u32::from_be_bytes(hdr) as usize;
            let mut sink = vec![0u8; len];
            let _ = s.read_exact(&mut sink);
            let bad = vec![0xAAu8; 64];
            let _ = s.write_all(&(bad.len() as u32).to_be_bytes());
            let _ = s.write_all(&bad);
        }
    });

    let err = accept_one_transfer(&listener, &handle, &recv_dir, &Limits::DEFAULT, |_| Ok(()))
        .unwrap_err();
    assert!(matches!(
        err,
        LanError::IntegrityMismatch(_) | LanError::Crypto(_)
    ));
    let _ = tx.join();
    assert_eq!(fs::read_dir(&recv_dir).unwrap().count(), 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn c14_receiver_host_qr_roundtrip_and_observed_cancel_progress() {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use capture_lan::{accept_one_transfer_observed, send_package_observed};

    let dir = temp_dir("observed");
    let pkg_path = dir.join("sample.gsCapture");
    make_sample_package(&pkg_path, "pkg_lan_04");
    let recv_dir = dir.join("recv");

    let (listener, handle) = open_receiver("127.0.0.1:0", "Desktop-Obs", &recv_dir, 60).unwrap();
    let offer_with_host = handle.offer.clone().with_receiver_host("192.168.1.42");
    let qr = offer_with_host.to_qr_json().unwrap();
    let parsed = PairingOffer::from_qr_json(&qr).unwrap();
    assert_eq!(parsed.receiver_host.as_deref(), Some("192.168.1.42"));
    assert_eq!(parsed.port, handle.offer.port);

    // Pre-cancelled sender aborts before connecting.
    let cancel = Arc::new(AtomicBool::new(true));
    let cancel_err = send_package_observed(
        &format!("127.0.0.1:{}", parsed.port),
        &parsed,
        &parsed.short_code,
        "phone-obs",
        "Phone Obs",
        &pkg_path,
        "pkg_lan_04",
        "proj_lan_test",
        "局域网测试",
        None,
        &cancel,
        |_| {},
    )
    .unwrap_err();
    assert_eq!(cancel_err, LanError::Cancelled);

    // Normal send emits connecting -> sending -> verifying -> completed.
    cancel.store(false, Ordering::SeqCst);
    let addr = format!("127.0.0.1:{}", parsed.port);
    let p_tx = pkg_path.clone();
    let code = parsed.short_code.clone();
    let offer_tx = parsed.clone();
    let tx = thread::spawn(move || {
        let mut stages = Vec::new();
        let res = send_package_observed(
            &addr,
            &offer_tx,
            &code,
            "phone-obs",
            "Phone Obs",
            &p_tx,
            "pkg_lan_04",
            "proj_lan_test",
            "局域网测试",
            None,
            &cancel,
            |ev| stages.push(ev.stage),
        );
        (res, stages)
    });

    let mut rx_stages = Vec::new();
    let got = accept_one_transfer_observed(
        &listener,
        &handle,
        &recv_dir,
        &Limits::DEFAULT,
        |_| Ok(()),
        |ev| rx_stages.push(ev.stage),
    )
    .unwrap();
    assert_eq!(got.verified_package.manifest.package_id, "pkg_lan_04");
    assert!(rx_stages.contains(&"receiving".to_string()));
    assert!(rx_stages.contains(&"verifying".to_string()));
    assert!(rx_stages.contains(&"completed".to_string()));

    let (tx_res, tx_stages) = tx.join().unwrap();
    assert!(!tx_res.unwrap().1);
    assert!(tx_stages.contains(&"connecting".to_string()));
    assert!(tx_stages.contains(&"sending".to_string()));
    assert!(tx_stages.contains(&"verifying".to_string()));
    assert!(tx_stages.contains(&"completed".to_string()));

    let _ = fs::remove_dir_all(&dir);
}
