//! Authenticated streaming weight encryption/decryption (`ChaCha20-Poly1305`, AEAD).
//!
//! Security & memory invariants:
//! - Keys are read strictly from environment variables (`--key-env <ENV_VAR>`), NEVER CLI arguments.
//! - Each tensor is encrypted in-place with a unique 12-byte nonce and bound via AAD (`tensor_name`),
//!   with 16-byte Poly1305 authentication tags stored in `.velta-enc.json`.
//! - Decryption runs strictly in RAM tensor-by-tensor inside `SafetensorsLoader` immediately before
//!   H2D upload — plaintext weights NEVER touch disk.
//! - Any wrong key, tampered byte, or swapped tensor fails Poly1305 authentication and zeroes the
//!   transient buffer immediately.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use chacha20poly1305::aead::rand_core::RngCore;
use chacha20poly1305::aead::{AeadInPlace, KeyInit, OsRng};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce, Tag};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{InferError, InferResult};
use crate::weights::safetensors::WeightDecryptor;

/// RAII cleanup guard for `.tmp` files written atomically before `rename`.
struct TempFileGuard {
    path: PathBuf,
    committed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            committed: false,
        }
    }

    fn commit(mut self, final_path: &Path) -> InferResult<()> {
        if final_path.exists() {
            let _ = fs::remove_file(final_path);
        }
        fs::rename(&self.path, final_path)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[inline]
fn wipe_bytes(buf: &mut [u8]) {
    buf.fill(0);
    std::hint::black_box(buf);
}

/// Filename of the AEAD tag/nonce manifest written inside encrypted model directories.
pub const ENCRYPTED_MANIFEST_NAME: &str = ".velta-enc.json";
const MANIFEST_FORMAT_V1: &str = "velta-chacha20poly1305-v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorCryptoEntry {
    nonce_hex: String,
    tag_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EncryptedManifest {
    format: String,
    salt_hex: String,
    tensors: HashMap<String, TensorCryptoEntry>,
}

/// Summary returned by [`encrypt_model_dir`].
#[derive(Debug, Clone)]
pub struct EncryptReport {
    pub shards_encrypted: usize,
    pub tensors_encrypted: usize,
    pub total_weight_bytes: u64,
    pub metadata_files_copied: usize,
}

/// Parse a 64-character hex string into a 32-byte ChaCha20-Poly1305 key.
/// Never echoes the raw key string in error messages.
pub fn parse_hex_key_32(hex_str: &str) -> InferResult<[u8; 32]> {
    let trimmed = hex_str.trim();
    if trimmed.len() != 64 {
        return Err(InferError::Weight(format!(
            "encryption key must be 64 hex characters (32 bytes), got {} chars",
            trimmed.len()
        )));
    }
    let mut key = [0u8; 32];
    let bytes = trimmed.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        key[i] = (hi << 4) | lo;
    }
    Ok(key)
}

/// Load a 32-byte hex encryption key strictly from environment variable `env_var`,
/// wiping transient raw hex string bytes from RAM immediately after parsing.
pub fn load_key_from_env(env_var: &str) -> InferResult<[u8; 32]> {
    let raw = std::env::var(env_var).map_err(|_| {
        InferError::Weight(format!(
            "encryption key environment variable '{env_var}' is not set"
        ))
    })?;
    let parsed = parse_hex_key_32(&raw).map_err(|e| {
        InferError::Weight(format!(
            "invalid key in environment variable '{env_var}': {e}"
        ))
    });
    let mut raw_bytes = raw.into_bytes();
    wipe_bytes(&mut raw_bytes);
    parsed
}

/// Returns `true` if `model_dir` contains an encrypted weight manifest (`.velta-enc.json`).
pub fn is_encrypted_model_dir(model_dir: &Path) -> bool {
    model_dir.join(ENCRYPTED_MANIFEST_NAME).is_file()
}

/// Streaming in-memory `ChaCha20-Poly1305` AEAD decryptor plugging directly into `SafetensorsLoader`.
pub struct ChaCha20WeightDecryptor {
    cipher: ChaCha20Poly1305,
    entries: HashMap<String, ([u8; 12], [u8; 16])>,
}

impl ChaCha20WeightDecryptor {
    /// Load `.velta-enc.json` manifest from `model_dir` and bind `key` (wiping stack copy of `key`).
    pub fn from_model_dir(model_dir: &Path, mut key: [u8; 32]) -> InferResult<Self> {
        let manifest_path = model_dir.join(ENCRYPTED_MANIFEST_NAME);
        let text = match fs::read_to_string(&manifest_path) {
            Ok(t) => t,
            Err(e) => {
                wipe_bytes(&mut key);
                return Err(InferError::Weight(format!(
                    "failed to read encrypted weight manifest {}: {e}",
                    manifest_path.display()
                )));
            }
        };
        let manifest: EncryptedManifest = match serde_json::from_str(&text) {
            Ok(m) => m,
            Err(e) => {
                wipe_bytes(&mut key);
                return Err(e.into());
            }
        };
        if manifest.format != MANIFEST_FORMAT_V1 {
            wipe_bytes(&mut key);
            return Err(InferError::Weight(format!(
                "unsupported encrypted weight manifest format: '{}'",
                manifest.format
            )));
        }

        let mut entries = HashMap::with_capacity(manifest.tensors.len());
        for (name, e) in manifest.tensors {
            let nonce = match parse_fixed_hex::<12>(&e.nonce_hex, "nonce") {
                Ok(n) => n,
                Err(err) => {
                    wipe_bytes(&mut key);
                    return Err(err);
                }
            };
            let tag = match parse_fixed_hex::<16>(&e.tag_hex, "tag") {
                Ok(t) => t,
                Err(err) => {
                    wipe_bytes(&mut key);
                    return Err(err);
                }
            };
            entries.insert(name, (nonce, tag));
        }

        let cipher = ChaCha20Poly1305::new(Key::from_slice(&key));
        wipe_bytes(&mut key);
        Ok(Self { cipher, entries })
    }

    /// Convenience helper loading the 32-byte hex key from `env_var` and manifest from `model_dir`.
    pub fn from_env_and_dir(model_dir: &Path, env_var: &str) -> InferResult<Self> {
        let key = load_key_from_env(env_var)?;
        Self::from_model_dir(model_dir, key)
    }
}

impl WeightDecryptor for ChaCha20WeightDecryptor {
    fn decrypt_in_place(&self, tensor_name: &str, data: &mut [u8]) -> InferResult<()> {
        let Some(&(nonce_bytes, tag_bytes)) = self.entries.get(tensor_name) else {
            data.fill(0);
            return Err(InferError::Weight(format!(
                "encrypted manifest missing AEAD entry for tensor '{tensor_name}'"
            )));
        };
        let nonce = Nonce::from_slice(&nonce_bytes);
        let tag = Tag::from_slice(&tag_bytes);
        if self
            .cipher
            .decrypt_in_place_detached(nonce, tensor_name.as_bytes(), data, tag)
            .is_err()
        {
            data.fill(0);
            return Err(InferError::Weight(format!(
                "ChaCha20-Poly1305 AEAD authentication failed for tensor '{tensor_name}': wrong key or tampered weight"
            )));
        }
        Ok(())
    }
}

/// Stream-encrypt every `.safetensors` shard in `src_dir` tensor-by-tensor into `dst_dir`
/// using `ChaCha20-Poly1305` (with AAD = tensor name, OS-CSPRNG 8-byte salt + unique u32 counter
/// nonce per tensor, atomic `.tmp` + rename writes), copy metadata/tokenizer JSON files, and emit
/// `.velta-enc.json`.
///
/// Peak Host RAM stays bounded to a single tensor even for 18+ GB sharded checkpoints.
pub fn encrypt_model_dir(
    src_dir: &Path,
    dst_dir: &Path,
    mut key: [u8; 32],
) -> InferResult<EncryptReport> {
    if !src_dir.is_dir() {
        wipe_bytes(&mut key);
        return Err(InferError::Weight(format!(
            "source model directory does not exist: {}",
            src_dir.display()
        )));
    }
    let canon_src = fs::canonicalize(src_dir)?;
    if dst_dir.exists() {
        let canon_dst = fs::canonicalize(dst_dir)?;
        if canon_src == canon_dst {
            wipe_bytes(&mut key);
            return Err(InferError::Weight(
                "destination directory --out must differ from source --model directory".into(),
            ));
        }
    }
    fs::create_dir_all(dst_dir)?;
    let canon_dst = fs::canonicalize(dst_dir)?;
    if canon_dst == canon_src {
        wipe_bytes(&mut key);
        return Err(InferError::Weight(
            "destination directory --out must differ from source --model directory".into(),
        ));
    }

    let cipher = ChaCha20Poly1305::new(Key::from_slice(&key));
    wipe_bytes(&mut key);

    // Cryptographically random 8-byte session salt from OS CSPRNG (`getrandom` via `OsRng`);
    // combined with monotonic `u32` tensor index -> strictly unique 12-byte nonce per tensor,
    // NEVER reusing a zero nonce under the data key.
    let mut salt8 = [0u8; 8];
    while salt8 == [0u8; 8] {
        OsRng.fill_bytes(&mut salt8);
    }

    let mut shard_paths = Vec::new();
    let mut metadata_files_copied = 0usize;

    for entry in fs::read_dir(src_dir)? {
        let entry = entry?;
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let ft = entry.file_type()?;
        if ft.is_dir() {
            if fname.starts_with('.') {
                continue;
            }
            if let Ok(canon_entry) = fs::canonicalize(&path) {
                if canon_entry == canon_dst {
                    continue;
                }
            }
            metadata_files_copied += copy_metadata_subdir(&path, &dst_dir.join(fname), &canon_dst)?;
            continue;
        }
        if !path.is_file() {
            continue;
        }
        if fname == ENCRYPTED_MANIFEST_NAME
            || fname.ends_with(".velta-w4")
            || fname.ends_with(".tmp")
        {
            continue;
        }
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            shard_paths.push(path);
        } else {
            fs::copy(&path, dst_dir.join(fname))?;
            metadata_files_copied += 1;
        }
    }
    shard_paths.sort();
    if shard_paths.is_empty() {
        return Err(InferError::Weight(format!(
            "no .safetensors files found in {}",
            src_dir.display()
        )));
    }

    let mut manifest_tensors: HashMap<String, TensorCryptoEntry> = HashMap::new();
    let mut tensor_counter: u32 = 0;
    let mut total_weight_bytes: u64 = 0;

    for shard_path in &shard_paths {
        let fname = shard_path
            .file_name()
            .ok_or_else(|| InferError::Weight("invalid shard filename".into()))?;
        let dst_shard = dst_dir.join(fname);
        let bytes = encrypt_single_shard(
            shard_path,
            &dst_shard,
            &cipher,
            salt8,
            &mut tensor_counter,
            &mut manifest_tensors,
        )?;
        total_weight_bytes = total_weight_bytes.saturating_add(bytes);
    }

    let manifest = EncryptedManifest {
        format: MANIFEST_FORMAT_V1.to_string(),
        salt_hex: encode_hex(&salt8),
        tensors: manifest_tensors,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    let manifest_final = dst_dir.join(ENCRYPTED_MANIFEST_NAME);
    let manifest_tmp = dst_dir.join(format!("{ENCRYPTED_MANIFEST_NAME}.tmp"));
    let guard = TempFileGuard::new(manifest_tmp.clone());
    {
        let mut mf = File::create(&manifest_tmp)?;
        mf.write_all(manifest_json.as_bytes())?;
        mf.flush()?;
        mf.sync_all()?;
    }
    guard.commit(&manifest_final)?;

    Ok(EncryptReport {
        shards_encrypted: shard_paths.len(),
        tensors_encrypted: tensor_counter as usize,
        total_weight_bytes,
        metadata_files_copied,
    })
}

/// Recursively copy non-hidden metadata subdirectories (such as `tokenizer-compat/`) from
/// `src_sub` to `dst_sub`, skipping `.velta-enc.json`, `.velta-w4`, `.tmp`, `.safetensors`,
/// hidden directories starting with `.`, and `canon_dst` itself.
fn copy_metadata_subdir(src_sub: &Path, dst_sub: &Path, canon_dst: &Path) -> InferResult<usize> {
    let mut copied = 0usize;
    for entry in fs::read_dir(src_sub)? {
        let entry = entry?;
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let ft = entry.file_type()?;
        if ft.is_dir() {
            if fname.starts_with('.') {
                continue;
            }
            if let Ok(canon_entry) = fs::canonicalize(&path) {
                if canon_entry == canon_dst {
                    continue;
                }
            }
            copied += copy_metadata_subdir(&path, &dst_sub.join(fname), canon_dst)?;
            continue;
        }
        if !path.is_file() {
            continue;
        }
        if fname == ENCRYPTED_MANIFEST_NAME
            || fname.ends_with(".velta-w4")
            || fname.ends_with(".tmp")
            || path.extension().and_then(|s| s.to_str()) == Some("safetensors")
        {
            continue;
        }
        fs::create_dir_all(dst_sub)?;
        fs::copy(&path, dst_sub.join(fname))?;
        copied += 1;
    }
    Ok(copied)
}

fn encrypt_single_shard(
    src_path: &Path,
    dst_path: &Path,
    cipher: &ChaCha20Poly1305,
    salt8: [u8; 8],
    tensor_counter: &mut u32,
    manifest: &mut HashMap<String, TensorCryptoEntry>,
) -> InferResult<u64> {
    let src_file = File::open(src_path)?;
    let file_len = src_file.metadata()?.len();
    let mut reader = BufReader::new(src_file);

    if file_len < 8 {
        return Err(InferError::Weight(format!(
            "safetensors shard truncated (<8B): {}",
            src_path.display()
        )));
    }
    let mut len_buf = [0u8; 8];
    reader.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > 256 * 1024 * 1024 || 8 + header_len > file_len {
        return Err(InferError::Weight(format!(
            "invalid safetensors header_len={header_len} in {}",
            src_path.display()
        )));
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    reader.read_exact(&mut header_bytes)?;
    let header_val: Value = serde_json::from_slice(&header_bytes)?;
    let map = header_val.as_object().ok_or_else(|| {
        InferError::Weight(format!(
            "safetensors header is not a JSON object in {}",
            src_path.display()
        ))
    })?;

    // Collect (start, end, name) sorted by ascending byte offset for single-pass streaming!
    let mut spans: Vec<(u64, u64, String)> = Vec::with_capacity(map.len());
    for (name, val) in map {
        if name == "__metadata__" {
            continue;
        }
        let offsets = val
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| InferError::Weight(format!("tensor '{name}' missing data_offsets")))?;
        if offsets.len() != 2 {
            return Err(InferError::Weight(format!(
                "tensor '{name}' invalid data_offsets"
            )));
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| InferError::Weight(format!("tensor '{name}' invalid start offset")))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| InferError::Weight(format!("tensor '{name}' invalid end offset")))?;
        if end < start {
            return Err(InferError::Weight(format!(
                "tensor '{name}' end < start ({end} < {start})"
            )));
        }
        spans.push((start, end, name.clone()));
    }
    spans.sort_by_key(|(start, _, _)| *start);

    let tmp_path = {
        let mut s = dst_path.as_os_str().to_os_string();
        s.push(".tmp");
        PathBuf::from(s)
    };
    let tmp_guard = TempFileGuard::new(tmp_path.clone());
    let mut writer = BufWriter::new(File::create(&tmp_path)?);
    writer.write_all(&len_buf)?;
    writer.write_all(&header_bytes)?;

    let data_section_len = file_len - (8 + header_len);
    let mut cursor = 0u64;
    let mut encrypted_bytes = 0u64;

    for (start, end, name) in spans {
        if start < cursor {
            return Err(InferError::Weight(format!(
                "overlapping safetensors span for '{name}': start={start} < cursor={cursor}"
            )));
        }
        if start > cursor {
            let gap = (start - cursor) as usize;
            let mut pad = vec![0u8; gap];
            reader.read_exact(&mut pad)?;
            writer.write_all(&pad)?;
        }

        let len = (end - start) as usize;
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;

        let idx = *tensor_counter;
        *tensor_counter = tensor_counter
            .checked_add(1)
            .ok_or_else(|| InferError::Weight("tensor count overflow (> u32::MAX)".into()))?;

        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[..8].copy_from_slice(&salt8);
        nonce_bytes[8..12].copy_from_slice(&idx.to_le_bytes());

        let tag = cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce_bytes), name.as_bytes(), &mut buf)
            .map_err(|_| {
                InferError::Weight(format!("ChaCha20-Poly1305 encryption failed for '{name}'"))
            })?;
        writer.write_all(&buf)?;

        let mut tag_arr = [0u8; 16];
        tag_arr.copy_from_slice(tag.as_slice());
        manifest.insert(
            name,
            TensorCryptoEntry {
                nonce_hex: encode_hex(&nonce_bytes),
                tag_hex: encode_hex(&tag_arr),
            },
        );
        cursor = end;
        encrypted_bytes = encrypted_bytes.saturating_add(len as u64);
    }

    // Copy any trailing padding after the last tensor verbatim
    if data_section_len > cursor {
        let tail_len = (data_section_len - cursor) as usize;
        let mut tail = vec![0u8; tail_len];
        reader.read_exact(&mut tail)?;
        writer.write_all(&tail)?;
    }

    writer.flush()?;
    let file = writer
        .into_inner()
        .map_err(|e| InferError::Io(e.into_error()))?;
    file.sync_all()?;
    drop(file);
    tmp_guard.commit(dst_path)?;
    Ok(encrypted_bytes)
}

fn hex_nibble(b: u8) -> InferResult<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(InferError::Weight("non-hex character in crypto field".into())),
    }
}

fn parse_fixed_hex<const N: usize>(hex_str: &str, label: &str) -> InferResult<[u8; N]> {
    let s = hex_str.trim();
    if s.len() != N * 2 {
        return Err(InferError::Weight(format!(
            "invalid {label} hex length: expected {}, got {}",
            N * 2,
            s.len()
        )));
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = (hex_nibble(bytes[i * 2])? << 4) | hex_nibble(bytes[i * 2 + 1])?;
    }
    Ok(out)
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archs::{LoadOptions, LoadedModel};
    use crate::core::backend::OpBackend;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{cosine_similarity, max_abs_err, DType, HostTensor};
    use crate::weights::{write_safetensors, QuantConfig};
    use std::sync::Arc;

    fn det_t(shape: Vec<usize>, seed: u64) -> HostTensor {
        let n: usize = shape.iter().product();
        let mut s = seed ^ 0x517C_C1B7_2722_0A95;
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
            vals.push(((u as f32) * 2.0 - 1.0) * 0.25);
        }
        HostTensor::from_f32(shape, &vals, DType::F32).unwrap()
    }

    #[test]
    fn chacha20_encrypt_load_bit_exact_and_wrong_key_rejected() {
        let pid = std::process::id();
        let src_dir = std::env::temp_dir().join(format!("velta_crypto_src_{pid}"));
        let enc_dir = std::env::temp_dir().join(format!("velta_crypto_enc_{pid}"));
        let _ = fs::remove_dir_all(&src_dir);
        let _ = fs::remove_dir_all(&enc_dir);
        fs::create_dir_all(&src_dir).unwrap();

        let (vocab, hidden, inter, heads, kv_heads, head_dim) = (32, 16, 32, 4, 2, 4);
        let cfg = format!(
            r#"{{
            "model_type": "qwen3",
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }}"#
        );
        fs::write(src_dir.join("config.json"), cfg).unwrap();

        let ones = |sh: Vec<usize>| {
            let n: usize = sh.iter().product();
            HostTensor::from_f32(sh, &vec![1.0; n], DType::F32).unwrap()
        };
        let owned = vec![
            ("model.embed_tokens.weight".to_string(), det_t(vec![vocab, hidden], 1)),
            ("model.layers.0.input_layernorm.weight".to_string(), ones(vec![hidden])),
            ("model.layers.0.self_attn.q_proj.weight".to_string(), det_t(vec![heads * head_dim, hidden], 2)),
            ("model.layers.0.self_attn.k_proj.weight".to_string(), det_t(vec![kv_heads * head_dim, hidden], 3)),
            ("model.layers.0.self_attn.v_proj.weight".to_string(), det_t(vec![kv_heads * head_dim, hidden], 4)),
            ("model.layers.0.self_attn.o_proj.weight".to_string(), det_t(vec![hidden, heads * head_dim], 5)),
            ("model.layers.0.self_attn.q_norm.weight".to_string(), ones(vec![head_dim])),
            ("model.layers.0.self_attn.k_norm.weight".to_string(), ones(vec![head_dim])),
            ("model.layers.0.post_attention_layernorm.weight".to_string(), ones(vec![hidden])),
            ("model.layers.0.mlp.gate_proj.weight".to_string(), det_t(vec![inter, hidden], 6)),
            ("model.layers.0.mlp.up_proj.weight".to_string(), det_t(vec![inter, hidden], 7)),
            ("model.layers.0.mlp.down_proj.weight".to_string(), det_t(vec![hidden, inter], 8)),
            ("model.norm.weight".to_string(), ones(vec![hidden])),
        ];
        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&src_dir.join("model.safetensors"), &refs).unwrap();

        // Synthetic test-only key (all deterministic bytes, never a real secret)
        let key_ok = parse_hex_key_32(
            "00112233445566778899aabbccddeeff0123456789abcdef0123456789abcdef",
        )
        .unwrap();
        let key_bad = parse_hex_key_32(
            "ffeeddccbbaa99887766554433221100fedcba9876543210fedcba9876543210",
        )
        .unwrap();

        let rep = encrypt_model_dir(&src_dir, &enc_dir, key_ok).unwrap();
        assert_eq!(rep.shards_encrypted, 1);
        assert_eq!(rep.tensors_encrypted, owned.len());
        assert!(is_encrypted_model_dir(&enc_dir));

        // Verify ciphertext on disk differs from plaintext on disk!
        let plain_bytes = fs::read(src_dir.join("model.safetensors")).unwrap();
        let enc_bytes = fs::read(enc_dir.join("model.safetensors")).unwrap();
        assert_eq!(plain_bytes.len(), enc_bytes.len());
        assert_ne!(plain_bytes, enc_bytes);

        let backend = CpuMockBackend::new(DType::F32);

        // 1. Loading encrypted dir without decryptor MUST fail cleanly
        assert!(LoadedModel::load(&enc_dir, &backend, &QuantConfig::default(), 64, false).is_err());

        // 2. Loading with WRONG key MUST fail AEAD auth
        let bad_dec = Arc::new(ChaCha20WeightDecryptor::from_model_dir(&enc_dir, key_bad).unwrap());
        let bad_opts = LoadOptions {
            decryptor: Some(bad_dec),
            ..Default::default()
        };
        assert!(
            LoadedModel::load_with_options(&enc_dir, &backend, &QuantConfig::default(), 64, &bad_opts)
                .is_err()
        );

        // 3. Loading with CORRECT key decrypts in RAM -> BIT-IDENTICAL logits (`cos == 1.000000`)!
        let m_plain = LoadedModel::load(&src_dir, &backend, &QuantConfig::default(), 64, false).unwrap();
        let good_dec = Arc::new(ChaCha20WeightDecryptor::from_model_dir(&enc_dir, key_ok).unwrap());
        let good_opts = LoadOptions {
            decryptor: Some(good_dec),
            ..Default::default()
        };
        let m_enc = LoadedModel::load_with_options(
            &enc_dir,
            &backend,
            &QuantConfig::default(),
            64,
            &good_opts,
        )
        .unwrap();

        let seq = [2u32, 7, 13, 4];
        let mut st_p = m_plain.new_state(&backend, 64).unwrap();
        let mut st_e = m_enc.new_state(&backend, 64).unwrap();
        let lp = m_plain.prefill(&backend, &seq, &mut st_p).unwrap();
        let le = m_enc.prefill(&backend, &seq, &mut st_e).unwrap();
        let vp = backend.download(&lp).unwrap().to_f32_vec().unwrap();
        let ve = backend.download(&le).unwrap().to_f32_vec().unwrap();
        assert_eq!(max_abs_err(&vp, &ve), 0.0);
        assert!((cosine_similarity(&vp, &ve) - 1.0).abs() < 1e-12);

        // 4. P1-2: Canonical same-dir alias (e.g. `src_dir/./`) MUST be rejected without corrupting source!
        let alias_src = src_dir.join(".");
        assert!(encrypt_model_dir(&src_dir, &alias_src, key_ok).is_err());

        // 5. P0-2: Loading encrypted model with W4A16 + `cache_path = Some(...)` succeeds in RAM
        //    and NEVER leaks plaintext weights into a `.velta-w4` file on disk!
        let forbidden_cache = enc_dir.join("must_never_be_written.velta-w4");
        let w4_cfg = crate::weights::QuantConfig {
            scheme: crate::weights::QuantScheme::W4A16Symmetric,
            group_size: 0, // per-channel for tiny hidden=16
            cache_path: Some(forbidden_cache.clone()),
        };
        let m_enc_w4 =
            LoadedModel::load_with_options(&enc_dir, &backend, &w4_cfg, 64, &good_opts).unwrap();
        let mut st_w4 = m_enc_w4.new_state(&backend, 64).unwrap();
        let _ = m_enc_w4.prefill(&backend, &seq, &mut st_w4).unwrap();
        assert!(
            !forbidden_cache.exists(),
            "encrypted model MUST NEVER write plaintext .velta-w4 cache to disk!"
        );

        let _ = fs::remove_dir_all(&src_dir);
        let _ = fs::remove_dir_all(&enc_dir);
    }

    #[test]
    fn encrypt_model_dir_preserves_tokenizer_compat_subdir() {
        let base = std::env::temp_dir().join(format!(
            "velta_crypto_subdir_test_{}",
            std::process::id()
        ));
        let src_dir = base.join("plain");
        let enc_dir = base.join("encrypted");
        let _ = fs::remove_dir_all(&base);
        let compat_dir = src_dir.join("tokenizer-compat");
        let hidden_dir = src_dir.join(".hidden");
        fs::create_dir_all(&compat_dir).unwrap();
        fs::create_dir_all(&hidden_dir).unwrap();

        let tok_json = serde_json::json!({
            "added_tokens": [
                { "id": 129, "content": "<|im_start|>", "special": true },
                { "id": 130, "content": "<|im_end|>", "special": true }
            ],
            "model": {
                "type": "BPE",
                "vocab": { "h": 104, "i": 105 },
                "merges": []
            }
        });
        fs::write(compat_dir.join("tokenizer.json"), tok_json.to_string()).unwrap();
        // Stray files that MUST NOT be copied from subdirectories:
        fs::write(compat_dir.join("skip.safetensors"), b"ignored").unwrap();
        fs::write(compat_dir.join("skip.tmp"), b"ignored").unwrap();
        fs::write(compat_dir.join("skip.velta-w4"), b"ignored").unwrap();
        fs::write(compat_dir.join(ENCRYPTED_MANIFEST_NAME), b"{}").unwrap();
        fs::write(hidden_dir.join("ignored.txt"), b"hidden").unwrap();

        let dummy = det_t(vec![4, 4], 99);
        write_safetensors(&src_dir.join("model.safetensors"), &[("w", &dummy)]).unwrap();

        let key = parse_hex_key_32(
            "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20",
        )
        .unwrap();
        let rep = encrypt_model_dir(&src_dir, &enc_dir, key).unwrap();
        assert_eq!(rep.shards_encrypted, 1);
        assert_eq!(rep.metadata_files_copied, 1);
        assert!(enc_dir.join("tokenizer-compat").join("tokenizer.json").is_file());
        assert!(!enc_dir.join("tokenizer.json").exists());
        assert!(!enc_dir.join("tokenizer-compat").join("skip.safetensors").exists());
        assert!(!enc_dir.join("tokenizer-compat").join("skip.tmp").exists());
        assert!(!enc_dir.join("tokenizer-compat").join("skip.velta-w4").exists());
        assert!(!enc_dir.join("tokenizer-compat").join(ENCRYPTED_MANIFEST_NAME).exists());
        assert!(!enc_dir.join(".hidden").exists());

        let tok = crate::serve::tokenizer::BpeTokenizer::from_model_dir(&enc_dir).unwrap();
        let ids = tok.encode("<|im_start|>hi<|im_end|>").unwrap();
        assert_eq!(ids, vec![129, 104, 105, 130]);

        let _ = fs::remove_dir_all(&base);
    }
}
