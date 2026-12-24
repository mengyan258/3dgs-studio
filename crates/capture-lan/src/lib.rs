//! Optional LAN transfer protocol for `.gsCapture` packages (CAP-P3-06).
//!
//! Security & UX invariants from `P3-多平台与增强采集.md`:
//! * Never keeps a listening port open permanently and never uploads automatically.
//! * Receiver explicitly creates a one-time pairing offer (short code or QR payload)
//!   with expiry and revocation. Offers carry no permanent credentials.
//! * Both sides confirm the transfer (device name, project name, package size).
//! * Transport uses ephemeral X25519 key agreement -> HKDF-SHA256 -> AES-256-GCM
//!   via `ring`. Every frame carries a sequence nonce and is authenticated before
//!   writing.
//! * Resume only continues from the same sender ID and package ID after verifying
//!   the prefix SHA-256 hash.
//! * Completed packages are validated by `capture_format::read_package` in an
//!   isolated receiving directory. Receiving never registers into a project or
//!   triggers training automatically.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use capture_format::{read_package, Limits, Package};
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM, NONCE_LEN};
use ring::agreement::{self, EphemeralPrivateKey, UnparsedPublicKey, X25519};
use ring::hkdf::{KeyType, Salt, HKDF_SHA256};
use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const PROTOCOL_VERSION: u32 = 1;
pub const DEFAULT_TTL_SECS: u64 = 180;
pub const CHUNK_SIZE: usize = 64 * 1024;
const MAX_CONTROL_FRAME: usize = 64 * 1024;
const MAX_ENCRYPTED_FRAME: usize = CHUNK_SIZE + 16 + 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LanError {
    Expired,
    Revoked,
    Rejected(String),
    WrongCode,
    WrongDevice,
    WrongPackage,
    IntegrityMismatch(String),
    Protocol(String),
    Crypto(String),
    InvalidPackage(String),
    Io(String),
    Cancelled,
    Duplicate(String),
}

impl std::fmt::Display for LanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Expired => write!(f, "LAN_EXPIRED: 一次性配对码已过期"),
            Self::Revoked => write!(f, "LAN_REVOKED: 接收会话已撤销"),
            Self::Rejected(msg) => write!(f, "LAN_REJECTED: {msg}"),
            Self::WrongCode => write!(f, "LAN_WRONG_CODE: 配对短码不匹配"),
            Self::WrongDevice => write!(f, "LAN_WRONG_DEVICE: 发送设备与断点记录不一致"),
            Self::WrongPackage => write!(f, "LAN_WRONG_PACKAGE: 包 ID 与断点记录不一致"),
            Self::IntegrityMismatch(msg) => write!(f, "LAN_INTEGRITY: {msg}"),
            Self::Protocol(msg) => write!(f, "LAN_PROTOCOL: {msg}"),
            Self::Crypto(msg) => write!(f, "LAN_CRYPTO: {msg}"),
            Self::InvalidPackage(msg) => write!(f, "LAN_INVALID_PACKAGE: {msg}"),
            Self::Io(msg) => write!(f, "LAN_IO: {msg}"),
            Self::Cancelled => write!(f, "LAN_CANCELLED: 传输已取消"),
            Self::Duplicate(msg) => write!(f, "LAN_DUPLICATE: {msg}"),
        }
    }
}

impl std::error::Error for LanError {}

impl From<std::io::Error> for LanError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}

/// Public one-time pairing offer shown as QR JSON or short code.
/// Carries no permanent credential or private key.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PairingOffer {
    pub version: u32,
    pub session_token: String,
    pub short_code: String,
    pub receiver_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receiver_host: Option<String>,
    pub port: u16,
    pub expires_at_unix: u64,
}

impl PairingOffer {
    pub fn with_receiver_host(mut self, host: impl Into<String>) -> Self {
        let s = host.into();
        let trimmed = s.trim().to_string();
        self.receiver_host = if trimmed.is_empty() { None } else { Some(trimmed) };
        self
    }

    pub fn is_expired(&self, now_unix: u64) -> bool {
        now_unix >= self.expires_at_unix
    }

    pub fn to_qr_json(&self) -> Result<String, LanError> {
        serde_json::to_string(self).map_err(|e| LanError::Protocol(e.to_string()))
    }

    pub fn from_qr_json(raw: &str) -> Result<Self, LanError> {
        let offer: Self =
            serde_json::from_str(raw).map_err(|e| LanError::Protocol(e.to_string()))?;
        if offer.version != PROTOCOL_VERSION {
            return Err(LanError::Protocol(format!(
                "不支持的配对协议版本: {}",
                offer.version
            )));
        }
        Ok(offer)
    }
}

/// Transfer metadata presented to both sides for explicit confirmation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TransferProposal {
    pub sender_id: String,
    pub sender_name: String,
    pub project_id: String,
    pub project_name: String,
    pub package_id: String,
    pub file_name: String,
    pub total_bytes: u64,
    pub package_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ClientHello {
    version: u32,
    session_token: String,
    client_public_key_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ServerHello {
    version: u32,
    server_public_key_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AuthProposal {
    short_code_proof_hex: String,
    proposal: TransferProposal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ServerDecision {
    accepted: bool,
    reject_reason: Option<String>,
    resume_offset: u64,
    prefix_sha256: String,
    duplicate_complete: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FinalReceipt {
    ok: bool,
    error: Option<String>,
    received_bytes: u64,
    verified_sha256: Option<String>,
    duplicate_skipped: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TransferProgress {
    pub stage: String, // "connecting" | "sending" | "receiving" | "verifying" | "completed"
    pub bytes_transferred: u64,
    pub total_bytes: u64,
    pub resumed_from_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct ReceivedPackage {
    pub path: PathBuf,
    pub proposal: TransferProposal,
    pub verified_package: Package,
    pub duplicate_skipped: bool,
}

#[derive(Debug, Clone)]
struct PartialState {
    sender_id: String,
    package_sha256: String,
    total_bytes: u64,
    part_path: PathBuf,
    received_bytes: u64,
    completed: bool,
}

/// Manages one-time authorization and resume state for an explicitly opened receiver.
#[derive(Default)]
struct ReceiverState {
    revoked: bool,
    partials: HashMap<String, PartialState>,
    completed_shas: HashMap<String, PathBuf>,
}

pub struct ReceiverHandle {
    pub offer: PairingOffer,
    cancelled: Arc<AtomicBool>,
    state: Arc<Mutex<ReceiverState>>,
}

impl ReceiverHandle {
    pub fn revoke(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Ok(mut st) = self.state.lock() {
            st.revoked = true;
        }
    }

    pub fn is_revoked(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
            || self.state.lock().map(|s| s.revoked).unwrap_or(true)
    }

    pub fn is_expired(&self) -> bool {
        self.offer.is_expired(now_unix())
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn from_hex(s: &str) -> Result<Vec<u8>, LanError> {
    if !s.len().is_multiple_of(2) {
        return Err(LanError::Protocol("十六进制长度非法".to_string()));
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let raw = s.as_bytes();
    for pair in raw.chunks_exact(2) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, LanError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(LanError::Protocol("非法十六进制字符".to_string())),
    }
}

struct AeadKeyLen;
impl KeyType for AeadKeyLen {
    fn len(&self) -> usize {
        32
    }
}

struct SessionCipher {
    key: LessSafeKey,
    nonce_base: [u8; NONCE_LEN],
    send_seq: u64,
    recv_seq: u64,
}

impl SessionCipher {
    fn derive(shared_secret: &[u8], session_token: &str) -> Result<Self, LanError> {
        let salt = Salt::new(HKDF_SHA256, session_token.as_bytes());
        let prk = salt.extract(shared_secret);

        let mut key_bytes = [0u8; 32];
        let info = [b"3dgs-capture-lan-v1-key".as_slice()];
        prk.expand(&info, AeadKeyLen)
            .map_err(|_| LanError::Crypto("HKDF 派生密钥失败".to_string()))?
            .fill(&mut key_bytes)
            .map_err(|_| LanError::Crypto("HKDF 填充密钥失败".to_string()))?;

        let mut nonce_base = [0u8; NONCE_LEN];
        struct NonceLen;
        impl KeyType for NonceLen {
            fn len(&self) -> usize {
                NONCE_LEN
            }
        }
        let n_info = [b"3dgs-capture-lan-v1-nonce".as_slice()];
        prk.expand(&n_info, NonceLen)
            .map_err(|_| LanError::Crypto("HKDF 派生 Nonce 失败".to_string()))?
            .fill(&mut nonce_base)
            .map_err(|_| LanError::Crypto("HKDF 填充 Nonce 失败".to_string()))?;

        let unbound = UnboundKey::new(&AES_256_GCM, &key_bytes)
            .map_err(|_| LanError::Crypto("初始化 AES-256-GCM 失败".to_string()))?;
        Ok(Self {
            key: LessSafeKey::new(unbound),
            nonce_base,
            send_seq: 0,
            recv_seq: 0,
        })
    }

    fn next_nonce(&self, seq: u64, dir: u8) -> Nonce {
        let mut bytes = self.nonce_base;
        bytes[0] ^= dir;
        let seq_bytes = seq.to_be_bytes();
        for i in 0..8 {
            bytes[4 + i] ^= seq_bytes[i];
        }
        Nonce::assume_unique_for_key(bytes)
    }

    fn seal(&mut self, dir: u8, plaintext: &[u8]) -> Result<Vec<u8>, LanError> {
        let seq = self.send_seq;
        self.send_seq += 1;
        let nonce = self.next_nonce(seq, dir);
        let mut buf = plaintext.to_vec();
        self.key
            .seal_in_place_append_tag(nonce, Aad::from(seq.to_be_bytes()), &mut buf)
            .map_err(|_| LanError::Crypto("加密数据帧失败".to_string()))?;
        Ok(buf)
    }

    fn open(&mut self, dir: u8, ciphertext: &[u8]) -> Result<Vec<u8>, LanError> {
        let seq = self.recv_seq;
        self.recv_seq += 1;
        let nonce = self.next_nonce(seq, dir);
        let mut buf = ciphertext.to_vec();
        let plain = self
            .key
            .open_in_place(nonce, Aad::from(seq.to_be_bytes()), &mut buf)
            .map_err(|_| LanError::IntegrityMismatch("认证解密失败，数据可能被篡改".to_string()))?;
        Ok(plain.to_vec())
    }
}

fn short_code_proof(session_token: &str, short_code: &str, shared_secret: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(session_token.as_bytes());
    hasher.update(b":");
    hasher.update(short_code.as_bytes());
    hasher.update(b":");
    hasher.update(shared_secret);
    to_hex(&hasher.finalize())
}

fn sha256_file_prefix(path: &Path, len: u64) -> Result<String, LanError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut remaining = len;
    let mut buf = [0u8; 32 * 1024];
    while remaining > 0 {
        let to_read = remaining.min(buf.len() as u64) as usize;
        let n = file.read(&mut buf[..to_read])?;
        if n == 0 {
            return Err(LanError::IntegrityMismatch("本地断点文件短于记录长度".to_string()));
        }
        hasher.update(&buf[..n]);
        remaining -= n as u64;
    }
    Ok(to_hex(&hasher.finalize()))
}

pub fn sha256_file(path: &Path) -> Result<String, LanError> {
    let len = fs::metadata(path)?.len();
    sha256_file_prefix(path, len)
}

fn write_frame(stream: &mut TcpStream, data: &[u8]) -> Result<(), LanError> {
    let len = u32::try_from(data.len())
        .map_err(|_| LanError::Protocol("数据帧过大".to_string()))?;
    stream.write_all(&len.to_be_bytes())?;
    stream.write_all(data)?;
    stream.flush()?;
    Ok(())
}

fn read_frame(stream: &mut TcpStream, max_len: usize) -> Result<Vec<u8>, LanError> {
    let mut hdr = [0u8; 4];
    stream.read_exact(&mut hdr)?;
    let len = u32::from_be_bytes(hdr) as usize;
    if len > max_len {
        return Err(LanError::Protocol(format!("数据帧超限: {len} > {max_len}")));
    }
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf)?;
    Ok(buf)
}

fn generate_offer(receiver_name: &str, port: u16, ttl_secs: u64) -> Result<PairingOffer, LanError> {
    let rng = SystemRandom::new();
    let mut token_bytes = [0u8; 16];
    rng.fill(&mut token_bytes)
        .map_err(|_| LanError::Crypto("生成会话令牌失败".to_string()))?;
    let mut code_bytes = [0u8; 4];
    rng.fill(&mut code_bytes)
        .map_err(|_| LanError::Crypto("生成短码失败".to_string()))?;
    let code_num = u32::from_be_bytes(code_bytes) % 1_000_000;

    Ok(PairingOffer {
        version: PROTOCOL_VERSION,
        session_token: to_hex(&token_bytes),
        short_code: format!("{code_num:06}"),
        receiver_name: receiver_name.to_string(),
        receiver_host: None,
        port,
        expires_at_unix: now_unix().saturating_add(ttl_secs),
    })
}

fn safe_part_file_name(package_id: &str) -> Result<String, LanError> {
    let valid = !package_id.is_empty()
        && package_id.len() <= 128
        && package_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if !valid {
        return Err(LanError::Protocol("非法的 packageId".to_string()));
    }
    Ok(format!("{package_id}.gsCapture"))
}

/// Opens a one-time TCP receiver on `bind_addr` (pass `127.0.0.1:0` for loopback tests).
/// Does not modify any project database or start training.
pub fn open_receiver(
    bind_addr: &str,
    receiver_name: &str,
    receive_dir: &Path,
    ttl_secs: u64,
) -> Result<(TcpListener, ReceiverHandle), LanError> {
    fs::create_dir_all(receive_dir)?;
    let listener = TcpListener::bind(bind_addr)?;
    let port = listener.local_addr()?.port();
    let offer = generate_offer(receiver_name, port, ttl_secs)?;
    let handle = ReceiverHandle {
        offer,
        cancelled: Arc::new(AtomicBool::new(false)),
        state: Arc::new(Mutex::new(ReceiverState::default())),
    };
    Ok((listener, handle))
}

fn accept_with_cancel(listener: &TcpListener, handle: &ReceiverHandle) -> Result<TcpStream, LanError> {
    listener.set_nonblocking(true)?;
    let res = loop {
        if handle.offer.is_expired(now_unix()) {
            break Err(LanError::Expired);
        }
        if handle.is_revoked() {
            break Err(LanError::Revoked);
        }
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                break Ok(stream);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => break Err(LanError::Io(e.to_string())),
        }
    };
    let _ = listener.set_nonblocking(false);
    res
}

/// Accepts and processes one incoming transfer on `listener`.
///
/// `confirm` is called with the authenticated proposal so the host can ask the
/// user to confirm or reject it.
pub fn accept_one_transfer<F>(
    listener: &TcpListener,
    handle: &ReceiverHandle,
    receive_dir: &Path,
    limits: &Limits,
    confirm: F,
) -> Result<ReceivedPackage, LanError>
where
    F: FnOnce(&TransferProposal) -> Result<(), String>,
{
    accept_one_transfer_observed(listener, handle, receive_dir, limits, confirm, |_| {})
}

/// Like [`accept_one_transfer`], with live progress callbacks and responsive
/// cancellation/expiry polling while waiting for incoming connections.
pub fn accept_one_transfer_observed<F, P>(
    listener: &TcpListener,
    handle: &ReceiverHandle,
    receive_dir: &Path,
    limits: &Limits,
    confirm: F,
    mut on_progress: P,
) -> Result<ReceivedPackage, LanError>
where
    F: FnOnce(&TransferProposal) -> Result<(), String>,
    P: FnMut(TransferProgress),
{
    if handle.offer.is_expired(now_unix()) {
        return Err(LanError::Expired);
    }
    if handle.cancelled.load(Ordering::SeqCst) {
        return Err(LanError::Revoked);
    }
    let mut stream = accept_with_cancel(listener, handle)?;
    stream.set_read_timeout(Some(Duration::from_secs(15)))?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;

    if handle.offer.is_expired(now_unix()) {
        return Err(LanError::Expired);
    }
    if handle.state.lock().map_err(|_| LanError::Protocol("状态锁异常".into()))?.revoked {
        return Err(LanError::Revoked);
    }

    // 1. Plaintext ephemeral X25519 key exchange bound to the one-time token.
    let hello_raw = read_frame(&mut stream, MAX_CONTROL_FRAME)?;
    let hello: ClientHello =
        serde_json::from_slice(&hello_raw).map_err(|e| LanError::Protocol(e.to_string()))?;
    if hello.version != PROTOCOL_VERSION || hello.session_token != handle.offer.session_token {
        return Err(LanError::Rejected("会话令牌不匹配".to_string()));
    }
    let client_pub = from_hex(&hello.client_public_key_hex)?;
    let rng = SystemRandom::new();
    let server_priv = EphemeralPrivateKey::generate(&X25519, &rng)
        .map_err(|_| LanError::Crypto("生成临时密钥失败".to_string()))?;
    let server_pub = server_priv
        .compute_public_key()
        .map_err(|_| LanError::Crypto("计算临时公钥失败".to_string()))?;
    let server_hello = ServerHello {
        version: PROTOCOL_VERSION,
        server_public_key_hex: to_hex(server_pub.as_ref()),
    };
    write_frame(
        &mut stream,
        &serde_json::to_vec(&server_hello).map_err(|e| LanError::Protocol(e.to_string()))?,
    )?;

    let shared_secret = agreement::agree_ephemeral(
        server_priv,
        &UnparsedPublicKey::new(&X25519, &client_pub),
        |secret| secret.to_vec(),
    )
    .map_err(|_| LanError::Crypto("密钥协商失败".to_string()))?;
    let mut cipher = SessionCipher::derive(&shared_secret, &handle.offer.session_token)?;

    // 2. Receive encrypted short-code proof + transfer proposal.
    let auth_ct = read_frame(&mut stream, MAX_CONTROL_FRAME + 32)?;
    let auth_pt = cipher.open(b'C', &auth_ct)?;
    let auth: AuthProposal =
        serde_json::from_slice(&auth_pt).map_err(|e| LanError::Protocol(e.to_string()))?;

    let expected_proof = short_code_proof(
        &handle.offer.session_token,
        &handle.offer.short_code,
        &shared_secret,
    );
    if auth.short_code_proof_hex != expected_proof {
        let decision = ServerDecision {
            accepted: false,
            reject_reason: Some("配对短码不匹配".to_string()),
            resume_offset: 0,
            prefix_sha256: String::new(),
            duplicate_complete: false,
        };
        let ct = cipher.seal(
            b'S',
            &serde_json::to_vec(&decision).map_err(|e| LanError::Protocol(e.to_string()))?,
        )?;
        let _ = write_frame(&mut stream, &ct);
        return Err(LanError::WrongCode);
    }

    let proposal = auth.proposal;
    if proposal.total_bytes > limits.max_package_bytes {
        let decision = ServerDecision {
            accepted: false,
            reject_reason: Some("采集包超过允许大小上限".to_string()),
            resume_offset: 0,
            prefix_sha256: String::new(),
            duplicate_complete: false,
        };
        let ct = cipher.seal(
            b'S',
            &serde_json::to_vec(&decision).map_err(|e| LanError::Protocol(e.to_string()))?,
        )?;
        let _ = write_frame(&mut stream, &ct);
        return Err(LanError::InvalidPackage("采集包超过大小上限".to_string()));
    }

    // Explicit user confirmation.
    if let Err(reason) = confirm(&proposal) {
        let decision = ServerDecision {
            accepted: false,
            reject_reason: Some(reason.clone()),
            resume_offset: 0,
            prefix_sha256: String::new(),
            duplicate_complete: false,
        };
        let ct = cipher.seal(
            b'S',
            &serde_json::to_vec(&decision).map_err(|e| LanError::Protocol(e.to_string()))?,
        )?;
        let _ = write_frame(&mut stream, &ct);
        return Err(LanError::Rejected(reason));
    }

    let file_name = safe_part_file_name(&proposal.package_id)?;
    let final_path = receive_dir.join(&file_name);
    let part_path = receive_dir.join(format!("{file_name}.part"));

    // 3. Check duplicate completion & resume constraints.
    let (resume_offset, prefix_sha256, duplicate_complete) = {
        let mut st = handle
            .state
            .lock()
            .map_err(|_| LanError::Protocol("状态锁异常".into()))?;
        if let Some(existing_path) = st.completed_shas.get(&proposal.package_sha256) {
            if existing_path.is_file() {
                (proposal.total_bytes, proposal.package_sha256.clone(), true)
            } else {
                st.completed_shas.remove(&proposal.package_sha256);
                (0, String::new(), false)
            }
        } else if let Some(prev) = st.partials.get(&proposal.package_id) {
            if prev.sender_id != proposal.sender_id {
                return Err(LanError::WrongDevice);
            }
            if prev.package_sha256 != proposal.package_sha256
                || prev.total_bytes != proposal.total_bytes
            {
                return Err(LanError::WrongPackage);
            }
            if prev.completed && final_path.is_file() {
                (proposal.total_bytes, proposal.package_sha256.clone(), true)
            } else if prev.part_path.is_file() && prev.received_bytes <= prev.total_bytes {
                let prefix = sha256_file_prefix(&prev.part_path, prev.received_bytes)?;
                (prev.received_bytes, prefix, false)
            } else {
                (0, String::new(), false)
            }
        } else {
            st.partials.insert(
                proposal.package_id.clone(),
                PartialState {
                    sender_id: proposal.sender_id.clone(),
                    package_sha256: proposal.package_sha256.clone(),
                    total_bytes: proposal.total_bytes,
                    part_path: part_path.clone(),
                    received_bytes: 0,
                    completed: false,
                },
            );
            (0, String::new(), false)
        }
    };

    let decision = ServerDecision {
        accepted: true,
        reject_reason: None,
        resume_offset,
        prefix_sha256,
        duplicate_complete,
    };
    let ct = cipher.seal(
        b'S',
        &serde_json::to_vec(&decision).map_err(|e| LanError::Protocol(e.to_string()))?,
    )?;
    write_frame(&mut stream, &ct)?;

    if duplicate_complete {
        let mut f = File::open(&final_path)?;
        let pkg = read_package(&mut f, limits)
            .map_err(|e| LanError::InvalidPackage(e.to_string()))?;
        let receipt = FinalReceipt {
            ok: true,
            error: None,
            received_bytes: proposal.total_bytes,
            verified_sha256: Some(proposal.package_sha256.clone()),
            duplicate_skipped: true,
        };
        let ct = cipher.seal(
            b'S',
            &serde_json::to_vec(&receipt).map_err(|e| LanError::Protocol(e.to_string()))?,
        )?;
        let _ = write_frame(&mut stream, &ct);
        return Ok(ReceivedPackage {
            path: final_path,
            proposal,
            verified_package: pkg,
            duplicate_skipped: true,
        });
    }

    // 4. Receive remaining encrypted chunks into isolated `.part` file.
    let mut out = if resume_offset > 0 {
        let mut f = OpenOptions::new().read(true).write(true).open(&part_path)?;
        f.set_len(resume_offset)?;
        f.seek(SeekFrom::Start(resume_offset))?;
        f
    } else {
        File::create(&part_path)?
    };
    let mut received = resume_offset;
    on_progress(TransferProgress {
        stage: "receiving".to_string(),
        bytes_transferred: received,
        total_bytes: proposal.total_bytes,
        resumed_from_bytes: resume_offset,
    });

    while received < proposal.total_bytes {
        if handle.cancelled.load(Ordering::SeqCst) {
            return Err(LanError::Cancelled);
        }
        let ct = read_frame(&mut stream, MAX_ENCRYPTED_FRAME)?;
        let chunk = cipher.open(b'C', &ct)?;
        let remaining = proposal.total_bytes - received;
        if chunk.is_empty() || chunk.len() as u64 > remaining {
            return Err(LanError::Protocol("分块长度超出剩余字节".to_string()));
        }
        out.write_all(&chunk)?;
        received += chunk.len() as u64;
        if let Ok(mut st) = handle.state.lock() {
            if let Some(p) = st.partials.get_mut(&proposal.package_id) {
                p.received_bytes = received;
            }
        }
        on_progress(TransferProgress {
            stage: "receiving".to_string(),
            bytes_transferred: received,
            total_bytes: proposal.total_bytes,
            resumed_from_bytes: resume_offset,
        });
    }
    out.flush()?;
    out.sync_all()?;
    drop(out);

    on_progress(TransferProgress {
        stage: "verifying".to_string(),
        bytes_transferred: received,
        total_bytes: proposal.total_bytes,
        resumed_from_bytes: resume_offset,
    });

    // 5. Verify full SHA-256 and `capture-format` integrity before finalizing.
    let actual_sha = sha256_file(&part_path)?;
    if actual_sha != proposal.package_sha256 {
        let _ = fs::remove_file(&part_path);
        if let Ok(mut st) = handle.state.lock() {
            st.partials.remove(&proposal.package_id);
        }
        let err = LanError::IntegrityMismatch("接收文件 SHA-256 与发送端声明不符".to_string());
        let receipt = FinalReceipt {
            ok: false,
            error: Some(err.to_string()),
            received_bytes: received,
            verified_sha256: Some(actual_sha),
            duplicate_skipped: false,
        };
        if let Ok(json) = serde_json::to_vec(&receipt) {
            if let Ok(ct) = cipher.seal(b'S', &json) {
                let _ = write_frame(&mut stream, &ct);
            }
        }
        return Err(err);
    }

    let mut pkg_file = File::open(&part_path)?;
    let verified_package = match read_package(&mut pkg_file, limits) {
        Ok(pkg) => pkg,
        Err(e) => {
            let _ = fs::remove_file(&part_path);
            if let Ok(mut st) = handle.state.lock() {
                st.partials.remove(&proposal.package_id);
            }
            let err = LanError::InvalidPackage(e.to_string());
            let receipt = FinalReceipt {
                ok: false,
                error: Some(err.to_string()),
                received_bytes: received,
                verified_sha256: Some(actual_sha),
                duplicate_skipped: false,
            };
            if let Ok(json) = serde_json::to_vec(&receipt) {
                if let Ok(ct) = cipher.seal(b'S', &json) {
                    let _ = write_frame(&mut stream, &ct);
                }
            }
            return Err(err);
        }
    };
    drop(pkg_file);

    fs::rename(&part_path, &final_path)?;
    if let Ok(mut st) = handle.state.lock() {
        if let Some(p) = st.partials.get_mut(&proposal.package_id) {
            p.completed = true;
            p.received_bytes = proposal.total_bytes;
        }
        st.completed_shas
            .insert(proposal.package_sha256.clone(), final_path.clone());
    }

    let receipt = FinalReceipt {
        ok: true,
        error: None,
        received_bytes: received,
        verified_sha256: Some(actual_sha),
        duplicate_skipped: false,
    };
    let ct = cipher.seal(
        b'S',
        &serde_json::to_vec(&receipt).map_err(|e| LanError::Protocol(e.to_string()))?,
    )?;
    write_frame(&mut stream, &ct)?;

    on_progress(TransferProgress {
        stage: "completed".to_string(),
        bytes_transferred: received,
        total_bytes: proposal.total_bytes,
        resumed_from_bytes: resume_offset,
    });

    Ok(ReceivedPackage {
        path: final_path,
        proposal,
        verified_package,
        duplicate_skipped: false,
    })
}

/// Sends a `.gsCapture` package to a receiver matching `offer`.
///
/// `max_bytes_this_attempt` allows tests to simulate an interruption mid-transfer.
#[allow(clippy::too_many_arguments)]
pub fn send_package(
    addr: &str,
    offer: &PairingOffer,
    short_code: &str,
    sender_id: &str,
    sender_name: &str,
    package_path: &Path,
    package_id: &str,
    project_id: &str,
    project_name: &str,
    max_bytes_this_attempt: Option<u64>,
) -> Result<(u64, bool), LanError> {
    let cancel = AtomicBool::new(false);
    send_package_observed(
        addr,
        offer,
        short_code,
        sender_id,
        sender_name,
        package_path,
        package_id,
        project_id,
        project_name,
        max_bytes_this_attempt,
        &cancel,
        |_| {},
    )
}

/// Sends a `.gsCapture` package with cooperative cancellation and progress callbacks.
#[allow(clippy::too_many_arguments)]
pub fn send_package_observed<P>(
    addr: &str,
    offer: &PairingOffer,
    short_code: &str,
    sender_id: &str,
    sender_name: &str,
    package_path: &Path,
    package_id: &str,
    project_id: &str,
    project_name: &str,
    max_bytes_this_attempt: Option<u64>,
    cancel: &AtomicBool,
    mut on_progress: P,
) -> Result<(u64, bool), LanError>
where
    P: FnMut(TransferProgress),
{
    if cancel.load(Ordering::SeqCst) {
        return Err(LanError::Cancelled);
    }
    if offer.is_expired(now_unix()) {
        return Err(LanError::Expired);
    }
    let total_bytes = fs::metadata(package_path)?.len();
    let package_sha256 = sha256_file(package_path)?;
    let file_name = package_path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| format!("{package_id}.gsCapture"));

    on_progress(TransferProgress {
        stage: "connecting".to_string(),
        bytes_transferred: 0,
        total_bytes,
        resumed_from_bytes: 0,
    });

    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(15)))?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;

    let rng = SystemRandom::new();
    let client_priv = EphemeralPrivateKey::generate(&X25519, &rng)
        .map_err(|_| LanError::Crypto("生成临时密钥失败".to_string()))?;
    let client_pub = client_priv
        .compute_public_key()
        .map_err(|_| LanError::Crypto("计算临时公钥失败".to_string()))?;
    let hello = ClientHello {
        version: PROTOCOL_VERSION,
        session_token: offer.session_token.clone(),
        client_public_key_hex: to_hex(client_pub.as_ref()),
    };
    write_frame(
        &mut stream,
        &serde_json::to_vec(&hello).map_err(|e| LanError::Protocol(e.to_string()))?,
    )?;

    let server_hello_raw = read_frame(&mut stream, MAX_CONTROL_FRAME)?;
    let server_hello: ServerHello =
        serde_json::from_slice(&server_hello_raw).map_err(|e| LanError::Protocol(e.to_string()))?;
    if server_hello.version != PROTOCOL_VERSION {
        return Err(LanError::Protocol("接收端协议版本不匹配".to_string()));
    }
    let server_pub = from_hex(&server_hello.server_public_key_hex)?;
    let shared_secret = agreement::agree_ephemeral(
        client_priv,
        &UnparsedPublicKey::new(&X25519, &server_pub),
        |secret| secret.to_vec(),
    )
    .map_err(|_| LanError::Crypto("密钥协商失败".to_string()))?;
    let mut cipher = SessionCipher::derive(&shared_secret, &offer.session_token)?;

    let proposal = TransferProposal {
        sender_id: sender_id.to_string(),
        sender_name: sender_name.to_string(),
        project_id: project_id.to_string(),
        project_name: project_name.to_string(),
        package_id: package_id.to_string(),
        file_name,
        total_bytes,
        package_sha256,
    };
    let auth = AuthProposal {
        short_code_proof_hex: short_code_proof(&offer.session_token, short_code, &shared_secret),
        proposal,
    };
    let ct = cipher.seal(
        b'C',
        &serde_json::to_vec(&auth).map_err(|e| LanError::Protocol(e.to_string()))?,
    )?;
    write_frame(&mut stream, &ct)?;

    let dec_ct = read_frame(&mut stream, MAX_CONTROL_FRAME + 32)?;
    let dec_pt = cipher.open(b'S', &dec_ct)?;
    let decision: ServerDecision =
        serde_json::from_slice(&dec_pt).map_err(|e| LanError::Protocol(e.to_string()))?;
    if !decision.accepted {
        return Err(LanError::Rejected(
            decision.reject_reason.unwrap_or_else(|| "接收端拒绝".to_string()),
        ));
    }
    if decision.duplicate_complete {
        let rc_ct = read_frame(&mut stream, MAX_CONTROL_FRAME + 32)?;
        let rc_pt = cipher.open(b'S', &rc_ct)?;
        let receipt: FinalReceipt =
            serde_json::from_slice(&rc_pt).map_err(|e| LanError::Protocol(e.to_string()))?;
        return if receipt.ok {
            Ok((receipt.received_bytes, true))
        } else {
            Err(LanError::IntegrityMismatch(
                receipt.error.unwrap_or_default(),
            ))
        };
    }

    if decision.resume_offset > 0 {
        let local_prefix = sha256_file_prefix(package_path, decision.resume_offset)?;
        if local_prefix != decision.prefix_sha256 {
            return Err(LanError::IntegrityMismatch(
                "本地前缀与接收端断点哈希不匹配".to_string(),
            ));
        }
    }

    let mut file = File::open(package_path)?;
    file.seek(SeekFrom::Start(decision.resume_offset))?;
    let mut sent = decision.resume_offset;
    let limit_end = max_bytes_this_attempt
        .map(|cap| sent.saturating_add(cap).min(total_bytes))
        .unwrap_or(total_bytes);
    let mut buf = vec![0u8; CHUNK_SIZE];

    on_progress(TransferProgress {
        stage: "sending".to_string(),
        bytes_transferred: sent,
        total_bytes,
        resumed_from_bytes: decision.resume_offset,
    });

    while sent < limit_end {
        if cancel.load(Ordering::SeqCst) {
            return Err(LanError::Cancelled);
        }
        let want = (limit_end - sent).min(buf.len() as u64) as usize;
        let n = file.read(&mut buf[..want])?;
        if n == 0 {
            break;
        }
        let ct = cipher.seal(b'C', &buf[..n])?;
        write_frame(&mut stream, &ct)?;
        sent += n as u64;
        on_progress(TransferProgress {
            stage: "sending".to_string(),
            bytes_transferred: sent,
            total_bytes,
            resumed_from_bytes: decision.resume_offset,
        });
    }

    if sent < total_bytes {
        return Err(LanError::Cancelled);
    }

    on_progress(TransferProgress {
        stage: "verifying".to_string(),
        bytes_transferred: sent,
        total_bytes,
        resumed_from_bytes: decision.resume_offset,
    });

    let rc_ct = read_frame(&mut stream, MAX_CONTROL_FRAME + 32)?;
    let rc_pt = cipher.open(b'S', &rc_ct)?;
    let receipt: FinalReceipt =
        serde_json::from_slice(&rc_pt).map_err(|e| LanError::Protocol(e.to_string()))?;
    if receipt.ok {
        on_progress(TransferProgress {
            stage: "completed".to_string(),
            bytes_transferred: receipt.received_bytes,
            total_bytes,
            resumed_from_bytes: decision.resume_offset,
        });
        Ok((receipt.received_bytes, receipt.duplicate_skipped))
    } else {
        Err(LanError::IntegrityMismatch(
            receipt.error.unwrap_or_else(|| "接收端校验失败".to_string()),
        ))
    }
}
