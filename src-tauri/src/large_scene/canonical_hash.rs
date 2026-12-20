//! Deterministic canonical SHA-256 encoder for LS inputs, plans, and manifests.
//!
//! Field order is fixed by callers. Strings are length-prefixed (`u64` LE) UTF-8,
//! integers are little-endian, and `f64` values normalize `-0.0` to `+0.0` and
//! reject non-finite values.

use sha2::{Digest, Sha256};

/// Incremental canonical SHA-256 hasher.
#[derive(Debug, Default)]
pub struct CanonicalHasher {
    hasher: Sha256,
}

impl CanonicalHasher {
    pub fn new() -> Self {
        Self {
            hasher: Sha256::new(),
        }
    }

    pub fn write_u8(&mut self, v: u8) {
        self.hasher.update([v]);
    }

    pub fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    pub fn write_u32(&mut self, v: u32) {
        self.hasher.update(v.to_le_bytes());
    }

    pub fn write_u64(&mut self, v: u64) {
        self.hasher.update(v.to_le_bytes());
    }

    pub fn write_i64(&mut self, v: i64) {
        self.hasher.update(v.to_le_bytes());
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        self.hasher.update(bytes);
    }

    pub fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    pub fn write_opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(val) => {
                self.write_bool(true);
                self.write_str(val);
            }
            None => self.write_bool(false),
        }
    }

    pub fn write_opt_u64(&mut self, v: Option<u64>) {
        match v {
            Some(val) => {
                self.write_bool(true);
                self.write_u64(val);
            }
            None => self.write_bool(false),
        }
    }

    /// Encode a finite `f64` with `-0.0` canonicalized to `+0.0`.
    pub fn write_f64(&mut self, v: f64) -> Result<(), String> {
        if !v.is_finite() {
            return Err(format!("规范哈希拒绝非有限浮点数: {v}"));
        }
        let canonical = if v == 0.0 { 0.0 } else { v };
        self.hasher.update(canonical.to_bits().to_le_bytes());
        Ok(())
    }

    pub fn write_f64_slice(&mut self, values: &[f64]) -> Result<(), String> {
        self.write_u64(values.len() as u64);
        for &v in values {
            self.write_f64(v)?;
        }
        Ok(())
    }

    pub fn write_opt_f64(&mut self, v: Option<f64>) -> Result<(), String> {
        match v {
            Some(val) => {
                self.write_bool(true);
                self.write_f64(val)?;
            }
            None => self.write_bool(false),
        }
        Ok(())
    }

    /// Finalize as lowercase hex SHA-256 string.
    pub fn finish_hex(self) -> String {
        let digest = self.hasher.finalize();
        let mut out = String::with_capacity(digest.len() * 2);
        for b in digest {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_hash_normalizes_negative_zero_and_rejects_non_finite() {
        let mut h_pos = CanonicalHasher::new();
        h_pos.write_str("ls-test");
        h_pos.write_f64(0.0).unwrap();
        h_pos.write_u32(7);

        let mut h_neg = CanonicalHasher::new();
        h_neg.write_str("ls-test");
        h_neg.write_f64(-0.0).unwrap();
        h_neg.write_u32(7);

        assert_eq!(h_pos.finish_hex(), h_neg.finish_hex());

        let mut h_nan = CanonicalHasher::new();
        assert!(h_nan.write_f64(f64::NAN).is_err());
        assert!(h_nan.write_f64(f64::INFINITY).is_err());
    }

    #[test]
    fn canonical_hash_matches_fixed_cross_platform_vector() {
        let mut h = CanonicalHasher::new();
        h.write_str("F1");
        h.write_u32(11);
        h.write_f64(0.5).unwrap();
        let digest = h.finish_hex();

        // Cross-check against explicit little-endian byte framing:
        // len("F1") as u64 LE + b"F1" + 11u32 LE + 0.5f64 LE
        let mut raw = Vec::new();
        raw.extend_from_slice(&2u64.to_le_bytes());
        raw.extend_from_slice(b"F1");
        raw.extend_from_slice(&11u32.to_le_bytes());
        raw.extend_from_slice(&0.5f64.to_bits().to_le_bytes());
        let expected = Sha256::digest(&raw);
        let expected_hex: String = expected.iter().map(|b| format!("{b:02x}")).collect();

        assert_eq!(digest, expected_hex);
        assert_eq!(
            digest,
            "147991fa497faafbeda71a9abe10d1de574aa68f9ef33fea3707c86983a8f6ee"
        );
    }
}
