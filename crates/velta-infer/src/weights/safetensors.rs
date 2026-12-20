use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;

use crate::core::tensor::{num_elems_of, DType, HostTensor};
use crate::error::{InferError, InferResult};

/// Hook for streaming in-memory decryption of protected model weights.
pub trait WeightDecryptor: Send + Sync {
    fn decrypt_in_place(&self, tensor_name: &str, data: &mut [u8]) -> InferResult<()>;
}

/// Default pass-through decryptor for plaintext open weights.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopDecryptor;

impl WeightDecryptor for NoopDecryptor {
    fn decrypt_in_place(&self, _tensor_name: &str, _data: &mut [u8]) -> InferResult<()> {
        Ok(())
    }
}

/// Metadata for a single tensor inside a safetensors shard.
#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub file_path: PathBuf,
    pub data_offset: u64,
    pub byte_len: usize,
}

/// Zero-unsafe streaming Safetensors reader supporting single-file and sharded checkpoints.
///
/// Reads ONLY the small JSON header on `open()`, then streams one tensor at a time via
/// `File::seek` + `read_exact` into a single reused scratch buffer so Host RAM stays small
/// even when loading multi-GB checkpoints on an 8 GB RAM host.
pub struct SafetensorsLoader {
    entries: HashMap<String, TensorEntry>,
    ordered_names: Vec<String>,
    decryptor: Arc<dyn WeightDecryptor>,
    open_files: HashMap<PathBuf, File>,
    scratch: Vec<u8>,
}

impl SafetensorsLoader {
    /// Open either a single `.safetensors` file, a directory containing
    /// `model.safetensors.index.json`, `model.safetensors`, or `*.safetensors` shards.
    pub fn open(path: &Path) -> InferResult<Self> {
        if path.is_file() {
            return Self::open_files(&[path.to_path_buf()]);
        }
        if !path.is_dir() {
            return Err(InferError::Weight(format!(
                "safetensors path does not exist: {}",
                path.display()
            )));
        }

        let index_path = path.join("model.safetensors.index.json");
        if index_path.is_file() {
            let text = std::fs::read_to_string(&index_path)?;
            let json: Value = serde_json::from_str(&text)?;
            let weight_map = json
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| {
                    InferError::Weight("model.safetensors.index.json missing weight_map".into())
                })?;
            let mut shard_set = BTreeMap::new();
            for shard_val in weight_map.values() {
                if let Some(fname) = shard_val.as_str() {
                    shard_set.insert(fname.to_string(), path.join(fname));
                }
            }
            let files: Vec<PathBuf> = shard_set.into_values().collect();
            if files.is_empty() {
                return Err(InferError::Weight(
                    "model.safetensors.index.json listed zero shard files".into(),
                ));
            }
            return Self::open_files(&files);
        }

        let single = path.join("model.safetensors");
        if single.is_file() {
            return Self::open_files(&[single]);
        }

        let mut shards: Vec<PathBuf> = std::fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
            .collect();
        shards.sort();
        if shards.is_empty() {
            return Err(InferError::Weight(format!(
                "no .safetensors files found in {}",
                path.display()
            )));
        }
        Self::open_files(&shards)
    }

    /// Open an explicit list of safetensors shard files and parse only their headers.
    pub fn open_files(files: &[PathBuf]) -> InferResult<Self> {
        let mut entries = HashMap::new();
        let mut ordered_names = Vec::new();
        for file_path in files {
            parse_shard_header(file_path, &mut entries, &mut ordered_names)?;
        }
        Ok(Self {
            entries,
            ordered_names,
            decryptor: Arc::new(NoopDecryptor),
            open_files: HashMap::new(),
            scratch: Vec::new(),
        })
    }

    pub fn with_decryptor(mut self, decryptor: Arc<dyn WeightDecryptor>) -> Self {
        self.decryptor = decryptor;
        self
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorEntry> {
        self.entries.get(name)
    }

    pub fn tensor_names(&self) -> &[String] {
        &self.ordered_names
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.entries.values().map(|e| e.byte_len as u64).sum()
    }

    /// Stream a single tensor from disk into the internal reusable scratch buffer and
    /// return its metadata + decrypted byte slice.
    pub fn read_tensor_into_scratch(&mut self, name: &str) -> InferResult<(&TensorEntry, &[u8])> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| InferError::Weight(format!("tensor not found: {name}")))?
            .clone();

        let file = match self.open_files.entry(entry.file_path.clone()) {
            std::collections::hash_map::Entry::Occupied(occ) => occ.into_mut(),
            std::collections::hash_map::Entry::Vacant(vac) => vac.insert(File::open(&entry.file_path)?),
        };
        file.seek(SeekFrom::Start(entry.data_offset))?;

        self.scratch.resize(entry.byte_len, 0);
        file.read_exact(&mut self.scratch)?;
        self.decryptor.decrypt_in_place(name, &mut self.scratch)?;

        let entry_ref = self.entries.get(name).expect("verified present");
        Ok((entry_ref, &self.scratch))
    }

    /// Stream a single tensor directly into a right-sized owned `HostTensor` without growing
    /// a persistent multi-GB scratch buffer in Host RAM.
    pub fn read_tensor_owned(&mut self, name: &str) -> InferResult<HostTensor> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| InferError::Weight(format!("tensor not found: {name}")))?
            .clone();

        let file = match self.open_files.entry(entry.file_path.clone()) {
            std::collections::hash_map::Entry::Occupied(occ) => occ.into_mut(),
            std::collections::hash_map::Entry::Vacant(vac) => vac.insert(File::open(&entry.file_path)?),
        };
        file.seek(SeekFrom::Start(entry.data_offset))?;

        let mut buf = vec![0u8; entry.byte_len];
        file.read_exact(&mut buf)?;
        self.decryptor.decrypt_in_place(name, &mut buf)?;
        HostTensor::from_raw(entry.shape, entry.dtype, buf)
    }

    /// Stream a single tensor into an owned `HostTensor` (alias for `read_tensor_owned`).
    pub fn read_tensor(&mut self, name: &str) -> InferResult<HostTensor> {
        self.read_tensor_owned(name)
    }

    /// Release the reusable scratch buffer and cached shard file descriptors once loading finishes.
    pub fn release_scratch(&mut self) {
        self.scratch.clear();
        self.scratch.shrink_to_fit();
        self.open_files.clear();
    }
}

fn parse_shard_header(
    file_path: &Path,
    entries: &mut HashMap<String, TensorEntry>,
    ordered_names: &mut Vec<String>,
) -> InferResult<()> {
    let mut f = File::open(file_path)?;
    let file_len = f.metadata()?.len();
    if file_len < 8 {
        return Err(InferError::Weight(format!(
            "safetensors file truncated (<8B): {}",
            file_path.display()
        )));
    }
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    // Guard against corrupted gigantic headers (> 256 MiB).
    if header_len == 0 || header_len > 256 * 1024 * 1024 || 8 + header_len > file_len {
        return Err(InferError::Weight(format!(
            "invalid safetensors header_len={header_len} in {}",
            file_path.display()
        )));
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    f.read_exact(&mut header_bytes)?;
    let header: Value = serde_json::from_slice(&header_bytes)?;
    let map = header.as_object().ok_or_else(|| {
        InferError::Weight(format!(
            "safetensors header is not a JSON object in {}",
            file_path.display()
        ))
    })?;

    let base_offset = 8u64 + header_len;
    for (name, val) in map {
        if name == "__metadata__" {
            continue;
        }
        let obj = val.as_object().ok_or_else(|| {
            InferError::Weight(format!("tensor header '{name}' is not an object"))
        })?;
        let dtype_str = obj
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| InferError::Weight(format!("tensor '{name}' missing dtype")))?;
        let dtype = DType::from_safetensors(dtype_str)?;

        let shape_arr = obj
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| InferError::Weight(format!("tensor '{name}' missing shape")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            let d = dim
                .as_u64()
                .ok_or_else(|| InferError::Weight(format!("tensor '{name}' invalid shape dim")))?;
            shape.push(d as usize);
        }

        let offsets = obj
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| InferError::Weight(format!("tensor '{name}' missing data_offsets")))?;
        if offsets.len() != 2 {
            return Err(InferError::Weight(format!(
                "tensor '{name}' data_offsets must have length 2"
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
        let byte_len = (end - start) as usize;
        let expected_bytes = dtype.byte_len(num_elems_of(&shape));
        if byte_len != expected_bytes {
            return Err(InferError::Weight(format!(
                "tensor '{name}' byte_len mismatch: header={byte_len}, expected={expected_bytes}"
            )));
        }
        let data_offset = base_offset
            .checked_add(start)
            .ok_or_else(|| InferError::Weight(format!("tensor '{name}' offset overflow")))?;
        if data_offset + (byte_len as u64) > file_len {
            return Err(InferError::Weight(format!(
                "tensor '{name}' exceeds file size ({} > {file_len})",
                data_offset + byte_len as u64
            )));
        }

        if !entries.contains_key(name) {
            ordered_names.push(name.clone());
        }
        entries.insert(
            name.clone(),
            TensorEntry {
                name: name.clone(),
                dtype,
                shape,
                file_path: file_path.to_path_buf(),
                data_offset,
                byte_len,
            },
        );
    }
    Ok(())
}

/// Write a single `.safetensors` file from in-memory `HostTensor`s (used by tests & tools).
pub fn write_safetensors(path: &Path, tensors: &[(&str, &HostTensor)]) -> InferResult<()> {
    let mut header = serde_json::Map::new();
    let mut cursor = 0usize;
    for (name, tensor) in tensors {
        let start = cursor;
        let end = cursor + tensor.data.len();
        cursor = end;
        let mut entry = serde_json::Map::new();
        entry.insert(
            "dtype".into(),
            Value::String(tensor.dtype.to_safetensors()?.to_string()),
        );
        entry.insert(
            "shape".into(),
            Value::Array(tensor.shape.iter().map(|&d| Value::from(d as u64)).collect()),
        );
        entry.insert(
            "data_offsets".into(),
            Value::Array(vec![Value::from(start as u64), Value::from(end as u64)]),
        );
        header.insert((*name).to_string(), Value::Object(entry));
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header))?;
    // Pad header with ASCII spaces to 8-byte alignment (standard safetensors practice).
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }

    let mut f = File::create(path)?;
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&header_bytes)?;
    for (_, tensor) in tensors {
        f.write_all(&tensor.data)?;
    }
    f.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorDecryptor(u8);
    impl WeightDecryptor for XorDecryptor {
        fn decrypt_in_place(&self, _name: &str, data: &mut [u8]) -> InferResult<()> {
            for b in data {
                *b ^= self.0;
            }
            Ok(())
        }
    }

    #[test]
    fn safetensors_streaming_roundtrip_and_decryptor() {
        let dir = std::env::temp_dir().join(format!(
            "velta_st_test_{}_{}",
            std::process::id(),
            1
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("model.safetensors");

        let t1 = HostTensor::from_f32(vec![2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], DType::BF16)
            .unwrap();
        let mut t2 = HostTensor::from_f32(vec![4], &[-1.5, 0.0, 2.25, 8.5], DType::F32).unwrap();
        // Encrypt t2 on disk with XOR 0x5A to verify streaming decrypt hook
        for b in &mut t2.data {
            *b ^= 0x5A;
        }
        let mut t1_enc = t1.clone();
        for b in &mut t1_enc.data {
            *b ^= 0x5A;
        }

        write_safetensors(&path, &[("w1", &t1_enc), ("w2", &t2)]).unwrap();

        let mut loader = SafetensorsLoader::open(&dir)
            .unwrap()
            .with_decryptor(Arc::new(XorDecryptor(0x5A)));
        assert!(loader.contains("w1"));
        assert!(loader.contains("w2"));
        let r1 = loader.read_tensor("w1").unwrap();
        assert_eq!(r1.shape, vec![2, 3]);
        assert_eq!(r1.to_f32_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let r2 = loader.read_tensor("w2").unwrap();
        assert_eq!(r2.to_f32_vec().unwrap(), vec![-1.5, 0.0, 2.25, 8.5]);
        loader.release_scratch();

        let _ = std::fs::remove_dir_all(&dir);
    }
}
