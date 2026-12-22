//! Runtime `dlopen` loader for `libascendcl.so`, `libnnopbase.so`, and `libopapi.so`.

use std::collections::HashSet;
use std::ffi::{c_void, OsStr};
use std::fmt;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;

use crate::error::{CannError, CannResult};
use crate::ffi::abi::*;
use crate::runtime::{LoadedLibraries, SymbolReport};

const LIB_ASCENDCL: &str = "libascendcl.so";
const LIB_NNOPBASE: &str = "libnnopbase.so";
const LIB_OPAPI: &str = "libopapi.so";

#[derive(Clone, Copy)]
pub(crate) struct AclnnOpPair<W: Copy> {
    pub get_ws: W,
    pub exec: AclnnExecFn,
}

#[derive(Clone, Copy)]
pub(crate) struct RuntimeFns {
    pub acl_init: AclInitFn,
    #[allow(dead_code)]
    pub acl_finalize: AclFinalizeFn,
    pub aclrt_get_device_count: AclrtGetDeviceCountFn,
    pub aclrt_set_device: AclrtSetDeviceFn,
    pub aclrt_reset_device: AclrtResetDeviceFn,
    pub aclrt_create_stream: AclrtCreateStreamFn,
    pub aclrt_destroy_stream: AclrtDestroyStreamFn,
    pub aclrt_synchronize_stream: AclrtSynchronizeStreamFn,
    pub aclrt_create_event: AclrtCreateEventFn,
    pub aclrt_destroy_event: AclrtDestroyEventFn,
    pub aclrt_record_event: AclrtRecordEventFn,
    pub aclrt_synchronize_event: AclrtSynchronizeEventFn,
    pub aclrt_stream_wait_event: AclrtStreamWaitEventFn,
    pub aclrt_event_elapsed_time: AclrtEventElapsedTimeFn,
    pub aclrt_malloc: AclrtMallocFn,
    pub aclrt_free: AclrtFreeFn,
    pub aclrt_malloc_host: AclrtMallocHostFn,
    pub aclrt_free_host: AclrtFreeHostFn,
    pub aclrt_memcpy: AclrtMemcpyFn,
    pub aclrt_memcpy_async: AclrtMemcpyAsyncFn,
    pub aclrt_memcpy_2d_async: Option<AclrtMemcpy2dAsyncFn>,
    #[allow(dead_code)]
    pub aclrt_memset: AclrtMemsetFn,
    pub aclrt_memset_async: AclrtMemsetAsyncFn,
    pub aclrt_get_mem_info: AclrtGetMemInfoFn,
    pub aclrt_get_soc_name: Option<AclrtGetSocNameFn>,
    pub acl_get_recent_err_msg: Option<AclGetRecentErrMsgFn>,
}

/// Optional Ascend 950PR quant operator availability probed via `dlsym` only.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Probe950Flags {
    pub has_dynamic_quant: bool,
    pub has_quant_batch_matmul_v3: bool,
    pub has_quant_matmul_v4: bool,
    pub has_add_rms_norm_dynamic_mx_quant: bool,
    pub has_swiglu_mx_quant: bool,
    pub has_grouped_matmul_mx_quant: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct GraphFns {
    pub capture_begin: AclmdlRICaptureBeginFn,
    pub capture_end: AclmdlRICaptureEndFn,
    pub execute_async: AclmdlRIExecuteAsyncFn,
    pub execute: AclmdlRIExecuteFn,
    pub destroy: AclmdlRIDestroyFn,
}

#[derive(Clone, Copy)]
pub(crate) struct MetaFns {
    pub acl_create_tensor: AclCreateTensorFn,
    pub acl_destroy_tensor: AclDestroyTensorFn,
    pub acl_create_scalar: AclCreateScalarFn,
    pub acl_destroy_scalar: AclDestroyScalarFn,
    pub acl_create_int_array: AclCreateIntArrayFn,
    pub acl_destroy_int_array: AclDestroyIntArrayFn,
    pub acl_create_tensor_list: AclCreateTensorListFn,
    pub acl_destroy_tensor_list: AclDestroyTensorListFn,
    pub acl_destroy_op_executor: Option<AclDestroyAclOpExecutorFn>,
}

#[derive(Clone, Copy)]
pub(crate) struct AclnnFns {
    pub mm: Option<AclnnOpPair<AclnnMatmulWsFn>>,
    pub matmul: Option<AclnnOpPair<AclnnMatmulWsFn>>,
    pub bmm: Option<AclnnOpPair<AclnnMatmulWsFn>>,
    pub rms_norm: Option<AclnnOpPair<AclnnRmsNormWsFn>>,
    pub add_rms_norm: Option<AclnnOpPair<AclnnAddRmsNormWsFn>>,
    pub rotary_pos_emb: Option<AclnnOpPair<AclnnRotaryPosEmbWsFn>>,
    pub silu: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub mul: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub muls: Option<AclnnOpPair<AclnnMulsWsFn>>,
    pub add: Option<AclnnOpPair<AclnnAddSubWsFn>>,
    pub inplace_add: Option<AclnnOpPair<AclnnInplaceAddWsFn>>,
    pub sub: Option<AclnnOpPair<AclnnAddSubWsFn>>,
    pub div: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub softmax: Option<AclnnOpPair<AclnnSoftmaxWsFn>>,
    pub cast: Option<AclnnOpPair<AclnnCastWsFn>>,
    pub embedding: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub inplace_copy: Option<AclnnOpPair<AclnnInplaceCopyWsFn>>,
    pub sigmoid: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub softplus: Option<AclnnOpPair<AclnnSoftplusWsFn>>,
    pub exp: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub rsqrt: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub argmax: Option<AclnnOpPair<AclnnArgMaxWsFn>>,
    pub prompt_flash_attention_v3: Option<AclnnOpPair<AclnnPromptFlashAttentionV3WsFn>>,
    pub incre_flash_attention_v4: Option<AclnnOpPair<AclnnIncreFlashAttentionV4WsFn>>,
    pub weight_quant_batch_matmul_v2: Option<AclnnOpPair<AclnnWeightQuantBatchMatmulV2WsFn>>,
    pub weight_quant_batch_matmul_v3: Option<AclnnOpPair<AclnnWeightQuantBatchMatmulV3WsFn>>,
    pub causal_conv1d_fn: Option<AclnnOpPair<AclnnCausalConv1dFnWsFn>>,
    pub causal_conv1d_update: Option<AclnnOpPair<AclnnCausalConv1dUpdateWsFn>>,
    pub chunk_gated_delta_rule: Option<AclnnOpPair<AclnnChunkGatedDeltaRuleWsFn>>,
    pub recurrent_gated_delta_rule: Option<AclnnOpPair<AclnnRecurrentGatedDeltaRuleWsFn>>,
    pub calculate_matmul_weight_size_v2: Option<AclnnCalculateMatmulWeightSizeV2Fn>,
    pub trans_matmul_weight: Option<AclnnOpPair<AclnnTransMatmulWeightWsFn>>,
    pub matmul_weight_nz: Option<AclnnOpPair<AclnnMatmulWsFn>>,
    pub weight_quant_batch_matmul_nz: Option<AclnnOpPair<AclnnWeightQuantBatchMatmulV2WsFn>>,
    pub moe_gating_top_k_softmax_v2: Option<AclnnOpPair<AclnnMoeGatingTopKSoftmaxV2WsFn>>,
    pub grouped_matmul_v4: Option<AclnnOpPair<AclnnGroupedMatmulV4WsFn>>,
    pub swi_glu: Option<AclnnOpPair<AclnnSwiGluWsFn>>,
    pub grouped_matmul_weight_nz: Option<AclnnOpPair<AclnnGroupedMatmulWeightNzWsFn>>,
    // Phase 1B verified Tier-1 ops (49)
    pub log: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub sin: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub cos: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub abs: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub neg: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub reciprocal: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub sqrt: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub gelu: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub erf: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub relu: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub tanh: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub floor: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub ceil: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub round: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub sign: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub min_all: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub max_all: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub maximum: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub minimum: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub eq_tensor: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub ne_tensor: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub le_tensor: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub ge_tensor: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub lt_tensor: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub gt_tensor: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub reduce_sum: Option<AclnnOpPair<AclnnReduceSumWsFn>>,
    pub amin: Option<AclnnOpPair<AclnnAminAmaxWsFn>>,
    pub amax: Option<AclnnOpPair<AclnnAminAmaxWsFn>>,
    pub min_dim: Option<AclnnOpPair<AclnnMinMaxDimWsFn>>,
    pub max_dim: Option<AclnnOpPair<AclnnMinMaxDimWsFn>>,
    pub argmin: Option<AclnnOpPair<AclnnArgMaxWsFn>>,
    pub s_where: Option<AclnnOpPair<AclnnSWhereWsFn>>,
    pub adds: Option<AclnnOpPair<AclnnAddsWsFn>>,
    pub pow_tensor_scalar: Option<AclnnOpPair<AclnnMulsWsFn>>,
    pub elu: Option<AclnnOpPair<AclnnEluWsFn>>,
    pub inplace_fill_scalar: Option<AclnnOpPair<AclnnInplaceFillScalarWsFn>>,
    pub index_select: Option<AclnnOpPair<AclnnIndexDimWsFn>>,
    pub gather: Option<AclnnOpPair<AclnnIndexDimWsFn>>,
    pub inplace_scatter: Option<AclnnOpPair<AclnnInplaceScatterWsFn>>,
    pub scatter: Option<AclnnOpPair<AclnnScatterWsFn>>,
    pub scatter_add: Option<AclnnOpPair<AclnnScatterAddWsFn>>,
    pub index_add: Option<AclnnOpPair<AclnnIndexAddWsFn>>,
    pub convolution: Option<AclnnOpPair<AclnnConvolutionWsFn>>,
    pub avg_pool2d: Option<AclnnOpPair<AclnnAvgPool2dWsFn>>,
    pub max_pool2d_with_indices: Option<AclnnOpPair<AclnnMaxPool2dWithIndicesWsFn>>,
    pub upsample_nearest_1d: Option<AclnnOpPair<AclnnUpsampleNearestWsFn>>,
    pub upsample_nearest_2d: Option<AclnnOpPair<AclnnUpsampleNearestWsFn>>,
    pub upsample_bilinear_2d: Option<AclnnOpPair<AclnnUpsampleBilinear2dWsFn>>,
    pub inplace_uniform: Option<AclnnOpPair<AclnnInplaceUniformWsFn>>,
    pub inplace_normal: Option<AclnnOpPair<AclnnInplaceNormalWsFn>>,
}

/// Owns the dynamically loaded CANN shared libraries and resolved symbol tables.
///
/// Field drop order ensures libraries unload in reverse dependency order (`libopapi` ->
/// `libnnopbase` -> `libascendcl`) only after every handle holding `Arc<CannLibraries>` drops.
pub(crate) struct CannLibraries {
    pub runtime: RuntimeFns,
    pub graph: Option<GraphFns>,
    pub meta: MetaFns,
    pub aclnn: AclnnFns,
    pub probe_950: Probe950Flags,
    pub loaded_libraries: LoadedLibraries,
    _opapi: Library,
    _nnopbase: Library,
    _ascendcl: Library,
    // Keep preloaded DT_NEEDED dependencies alive strictly longer than the three core libraries.
    _preloaded_deps: Vec<Library>,
}

impl fmt::Debug for CannLibraries {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CannLibraries")
            .field("acl_graph", &self.graph.is_some())
            .finish_non_exhaustive()
    }
}

// SAFETY: Resolved C function pointers and `libloading::Library` handles are immutable after load
// and safe to share across threads.
unsafe impl Send for CannLibraries {}
unsafe impl Sync for CannLibraries {}

#[cfg(unix)]
unsafe fn open_library_raw(path: &str) -> Result<Library, libloading::Error> {
    let flags = libloading::os::unix::RTLD_NOW | libloading::os::unix::RTLD_GLOBAL;
    libloading::os::unix::Library::open(Some(path), flags).map(Into::into)
}

#[cfg(not(unix))]
unsafe fn open_library_raw(path: &str) -> Result<Library, libloading::Error> {
    Library::new(path)
}

#[cfg(unix)]
unsafe fn open_library_lazy_global(path: &str) -> Result<Library, libloading::Error> {
    let flags = libloading::os::unix::RTLD_LAZY | libloading::os::unix::RTLD_GLOBAL;
    libloading::os::unix::Library::open(Some(path), flags).map(Into::into)
}

#[cfg(not(unix))]
unsafe fn open_library_lazy_global(path: &str) -> Result<Library, libloading::Error> {
    Library::new(path)
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn read_i64_le(buf: &[u8], off: usize) -> i64 {
    i64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Pure-Rust ELF64 (little-endian) `DT_NEEDED` parser used to preload transitive CANN/driver
/// dependencies when `LD_LIBRARY_PATH` is unset (`env -i` zero-`set_env.sh` mode).
pub(crate) fn parse_elf64_dt_needed_from_reader<R: Read + Seek>(r: &mut R) -> Vec<String> {
    const MAX_PHNUM: usize = 128;
    const MAX_SECTION_BYTES: u64 = 4 * 1024 * 1024;
    const PT_LOAD: u32 = 1;
    const PT_DYNAMIC: u32 = 2;
    const DT_NULL: i64 = 0;
    const DT_NEEDED: i64 = 1;
    const DT_STRTAB: i64 = 5;
    const DT_STRSZ: i64 = 10;

    if r.seek(SeekFrom::Start(0)).is_err() {
        return Vec::new();
    }
    let mut ehdr = [0u8; 64];
    if r.read_exact(&mut ehdr).is_err() {
        return Vec::new();
    }
    if &ehdr[0..4] != b"\x7fELF" || ehdr[4] != 2 || ehdr[5] != 1 {
        return Vec::new();
    }
    let e_phoff = read_u64_le(&ehdr, 32);
    let e_phentsize = read_u16_le(&ehdr, 54) as usize;
    let e_phnum = read_u16_le(&ehdr, 56) as usize;
    if e_phentsize < 56 || e_phnum == 0 || e_phnum > MAX_PHNUM {
        return Vec::new();
    }

    let mut load_segs: Vec<(u64, u64, u64)> = Vec::new();
    let mut dyn_seg: Option<(u64, u64)> = None;
    let mut phdr = [0u8; 56];
    for i in 0..e_phnum {
        let Some(off) = e_phoff.checked_add((i * e_phentsize) as u64) else {
            return Vec::new();
        };
        if r.seek(SeekFrom::Start(off)).is_err() || r.read_exact(&mut phdr).is_err() {
            return Vec::new();
        }
        let p_type = read_u32_le(&phdr, 0);
        let p_offset = read_u64_le(&phdr, 8);
        let p_vaddr = read_u64_le(&phdr, 16);
        let p_filesz = read_u64_le(&phdr, 32);
        if p_type == PT_LOAD {
            load_segs.push((p_vaddr, p_offset, p_filesz));
        } else if p_type == PT_DYNAMIC {
            dyn_seg = Some((p_offset, p_filesz));
        }
    }

    let Some((dyn_off, dyn_sz)) = dyn_seg else {
        return Vec::new();
    };
    if dyn_sz == 0 || dyn_sz > MAX_SECTION_BYTES {
        return Vec::new();
    }
    let mut dyn_buf = vec![0u8; dyn_sz as usize];
    if r.seek(SeekFrom::Start(dyn_off)).is_err() || r.read_exact(&mut dyn_buf).is_err() {
        return Vec::new();
    }

    let mut needed_offsets = Vec::new();
    let mut strtab_vaddr: Option<u64> = None;
    let mut strsz: Option<u64> = None;
    for chunk in dyn_buf.as_chunks::<16>().0 {
        let d_tag = read_i64_le(chunk, 0);
        let d_val = read_u64_le(chunk, 8);
        match d_tag {
            DT_NULL => break,
            DT_NEEDED => needed_offsets.push(d_val),
            DT_STRTAB => strtab_vaddr = Some(d_val),
            DT_STRSZ => strsz = Some(d_val),
            _ => {}
        }
    }

    let (Some(vaddr_target), Some(str_len)) = (strtab_vaddr, strsz) else {
        return Vec::new();
    };
    if str_len == 0 || str_len > MAX_SECTION_BYTES {
        return Vec::new();
    }
    let Some(strtab_off) = load_segs.iter().find_map(|&(vaddr, off, filesz)| {
        if vaddr_target >= vaddr && vaddr_target < vaddr.saturating_add(filesz) {
            off.checked_add(vaddr_target - vaddr)
        } else {
            None
        }
    }) else {
        return Vec::new();
    };

    let mut strtab = vec![0u8; str_len as usize];
    if r.seek(SeekFrom::Start(strtab_off)).is_err() || r.read_exact(&mut strtab).is_err() {
        return Vec::new();
    }

    let mut out = Vec::new();
    for off in needed_offsets {
        let Ok(start) = usize::try_from(off) else {
            continue;
        };
        if start >= strtab.len() {
            continue;
        }
        let rel_end = strtab[start..]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(strtab.len() - start);
        if rel_end == 0 {
            continue;
        }
        if let Ok(name) = std::str::from_utf8(&strtab[start..start + rel_end]) {
            out.push(name.to_string());
        }
    }
    out
}

fn parse_elf64_dt_needed(path: &Path) -> Vec<String> {
    let Ok(mut file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    parse_elf64_dt_needed_from_reader(&mut file)
}

fn dependency_search_dirs(roots: &[PathBuf], arch_dir: &str, opp_arch: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for root in roots {
        push_unique_path(&mut dirs, root.join(arch_dir).join("lib64"));
        if arch_dir != "aarch64-linux" {
            push_unique_path(&mut dirs, root.join("aarch64-linux").join("lib64"));
        }
        push_unique_path(&mut dirs, root.join("lib64"));
        push_unique_path(&mut dirs, root.join("runtime").join("lib64"));
        push_unique_path(
            &mut dirs,
            root.join("opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux")
                .join(opp_arch),
        );
        push_unique_path(&mut dirs, root.join("toolkit").join("lib64"));
        push_unique_path(&mut dirs, root.join("compiler").join("lib64"));
    }
    push_unique_path(&mut dirs, PathBuf::from("/usr/local/Ascend/driver/lib64"));
    push_unique_path(
        &mut dirs,
        PathBuf::from("/usr/local/Ascend/driver/lib64/common"),
    );
    push_unique_path(
        &mut dirs,
        PathBuf::from("/usr/local/Ascend/driver/lib64/driver"),
    );
    dirs
}

unsafe fn preload_elf_dependencies(
    path: &Path,
    search_dirs: &[PathBuf],
    visited: &mut HashSet<String>,
    preloaded: &mut Vec<Library>,
) {
    for soname in parse_elf64_dt_needed(path) {
        if soname.is_empty() || soname.contains('/') || soname.contains('\\') {
            continue;
        }
        if visited.contains(&soname) {
            continue;
        }
        let Some(dep_path) = search_dirs
            .iter()
            .map(|dir| dir.join(&soname))
            .find(|candidate| candidate.is_file())
        else {
            continue;
        };
        visited.insert(soname);
        preload_elf_dependencies(&dep_path, search_dirs, visited, preloaded);
        if let Some(dep_str) = dep_path.to_str() {
            if let Ok(lib) = open_library_lazy_global(dep_str) {
                preloaded.push(lib);
            }
        }
    }
}

unsafe fn preload_named_sonames(
    sonames: &[&str],
    search_dirs: &[PathBuf],
    visited: &mut HashSet<String>,
    preloaded: &mut Vec<Library>,
) {
    for &soname in sonames {
        if visited.contains(soname) {
            continue;
        }
        let Some(dep_path) = search_dirs
            .iter()
            .map(|dir| dir.join(soname))
            .find(|candidate| candidate.is_file())
        else {
            continue;
        };
        visited.insert(soname.to_string());
        preload_elf_dependencies(&dep_path, search_dirs, visited, preloaded);
        if let Some(dep_str) = dep_path.to_str() {
            if let Ok(lib) = open_library_lazy_global(dep_str) {
                preloaded.push(lib);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InferredCannEnv {
    pub cann_root: PathBuf,
    pub opp_path: Option<PathBuf>,
    pub aicpu_path: Option<PathBuf>,
}

fn push_unique_path(out: &mut Vec<PathBuf>, path: PathBuf) {
    if !path.as_os_str().is_empty() && !out.iter().any(|existing| existing == &path) {
        out.push(path);
    }
}

fn push_unique_string(out: &mut Vec<String>, path: String) {
    if !path.is_empty() && !out.iter().any(|existing| existing == &path) {
        out.push(path);
    }
}

fn parse_version_key(name: &str) -> (Vec<u64>, &str) {
    let ver = name.strip_prefix("cann-").unwrap_or(name);
    let mut nums = Vec::new();
    for part in ver.split('.') {
        let digits: String = part.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<u64>() {
            nums.push(n);
        } else {
            break;
        }
    }
    (nums, name)
}

fn join_slash(root: &Path, suffix: &str) -> String {
    let base = root
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string();
    if base.is_empty() {
        format!("/{suffix}")
    } else {
        format!("{base}/{suffix}")
    }
}

/// Discovers candidate Ascend CANN installation roots in priority order without requiring `set_env.sh`.
pub(crate) fn discover_cann_roots_with(env_roots: &[String], scan_bases: &[&Path]) -> Vec<PathBuf> {
    let mut roots = Vec::new();

    for raw in env_roots {
        let trimmed = raw.trim().trim_end_matches(['/', '\\']);
        if !trimmed.is_empty() {
            push_unique_path(&mut roots, PathBuf::from(trimmed));
        }
    }

    for &base in scan_bases {
        for latest_rel in ["cann/latest", "ascend-toolkit/latest", "nnrt/latest"] {
            let candidate = base.join(latest_rel);
            if candidate.is_dir() {
                push_unique_path(&mut roots, candidate);
            }
        }

        let mut versioned: Vec<(Vec<u64>, String, PathBuf)> = Vec::new();
        if let Ok(entries) = std::fs::read_dir(base) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("cann-") {
                    let (nums, _) = parse_version_key(&name);
                    versioned.push((nums, name, path));
                }
            }
        }
        let toolkit_dir = base.join("ascend-toolkit");
        if let Ok(entries) = std::fs::read_dir(&toolkit_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let name = entry.file_name().to_string_lossy().into_owned();
                if name == "latest" {
                    continue;
                }
                let (nums, _) = parse_version_key(&name);
                if !nums.is_empty() {
                    versioned.push((nums, name, path));
                }
            }
        }
        versioned.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for (_, _, path) in versioned {
            push_unique_path(&mut roots, path);
        }
    }

    push_unique_path(&mut roots, PathBuf::from("/usr/local/Ascend/cann-9.2.1"));
    push_unique_path(
        &mut roots,
        PathBuf::from("/usr/local/Ascend/ascend-toolkit/latest"),
    );
    roots
}

fn discover_cann_roots() -> Vec<PathBuf> {
    let mut env_roots = Vec::new();
    for key in [
        "ASCEND_HOME_PATH",
        "ASCEND_TOOLKIT_HOME",
        "ASCEND_AICPU_PATH",
    ] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                env_roots.push(trimmed.to_string());
            }
        }
    }
    if let Ok(opp) = std::env::var("ASCEND_OPP_PATH") {
        let p = Path::new(opp.trim());
        if p.file_name() == Some(OsStr::new("opp")) {
            if let Some(parent) = p.parent() {
                let parent_str = parent.to_string_lossy().into_owned();
                if !parent_str.is_empty() {
                    env_roots.push(parent_str);
                }
            }
        }
    }
    let scan_bases = [Path::new("/usr/local/Ascend")];
    discover_cann_roots_with(&env_roots, &scan_bases)
}

/// Builds deduplicated shared library candidate paths (never including `stub/`).
pub(crate) fn candidate_library_paths_with(
    soname: &str,
    arch_dir: &str,
    opp_arch: &str,
    roots: &[PathBuf],
) -> Vec<String> {
    let mut paths = vec![soname.to_string()];
    for root in roots {
        push_unique_string(&mut paths, join_slash(root, &format!("{arch_dir}/lib64/{soname}")));
        if arch_dir != "aarch64-linux" {
            push_unique_string(
                &mut paths,
                join_slash(root, &format!("aarch64-linux/lib64/{soname}")),
            );
        }
        push_unique_string(&mut paths, join_slash(root, &format!("lib64/{soname}")));
        push_unique_string(
            &mut paths,
            join_slash(root, &format!("runtime/lib64/{soname}")),
        );
        if soname == LIB_OPAPI {
            push_unique_string(
                &mut paths,
                join_slash(
                    root,
                    &format!("opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/{opp_arch}/{soname}"),
                ),
            );
        }
    }
    paths
}

#[cfg(test)]
pub(crate) fn candidate_library_paths(soname: &str) -> Vec<String> {
    let arch_dir = if cfg!(target_arch = "x86_64") {
        "x86_64-linux"
    } else {
        "aarch64-linux"
    };
    let opp_arch = if cfg!(target_arch = "x86_64") {
        "x86_64"
    } else {
        "aarch64"
    };
    let roots = discover_cann_roots();
    candidate_library_paths_with(soname, arch_dir, opp_arch, &roots)
}

/// Infers `ASCEND_HOME_PATH`, `ASCEND_OPP_PATH`, and `ASCEND_AICPU_PATH` from loaded `.so` paths
/// or discovered installation roots.
pub(crate) fn infer_cann_env(loaded_paths: &[&str], roots: &[PathBuf]) -> Option<InferredCannEnv> {
    let mut root_found: Option<PathBuf> = None;

    for raw in loaded_paths {
        let path = Path::new(raw);
        if !path.is_absolute() {
            continue;
        }
        for ancestor in path.ancestors() {
            if ancestor.join("opp").is_dir() {
                root_found = Some(ancestor.to_path_buf());
                break;
            }
        }
        if root_found.is_some() {
            break;
        }
    }

    if root_found.is_none() {
        for root in roots {
            if root.join("opp").is_dir()
                || root.join("aarch64-linux").join("lib64").is_dir()
                || root.join("x86_64-linux").join("lib64").is_dir()
                || root.join("lib64").is_dir()
            {
                root_found = Some(root.clone());
                break;
            }
        }
    }

    let cann_root = root_found?;
    let opp_path = Some(cann_root.join("opp")).filter(|p| p.is_dir());
    let has_aicpu = cann_root.join("opp/built-in/op_impl/aicpu").is_dir()
        || cann_root
            .join("opp/built-in/op_impl/aicpu/aicpu_kernel")
            .is_dir();
    let aicpu_path = has_aicpu.then(|| cann_root.clone());
    Some(InferredCannEnv {
        cann_root,
        opp_path,
        aicpu_path,
    })
}

fn set_env_if_unset(key: &str, value: &Path) {
    if std::env::var_os(key).is_none_or(|v| v.is_empty()) && value.is_dir() {
        std::env::set_var(key, value);
    }
}

unsafe fn load_library(
    soname: &str,
    roots: &[PathBuf],
    arch_dir: &str,
    opp_arch: &str,
    search_dirs: &[PathBuf],
    visited: &mut HashSet<String>,
    preloaded: &mut Vec<Library>,
) -> CannResult<(Library, String)> {
    let candidates = candidate_library_paths_with(soname, arch_dir, opp_arch, roots);
    let mut first_existing_err: Option<String> = None;
    let mut last_err = String::new();
    for path in &candidates {
        match open_library_raw(path) {
            Ok(lib) => return Ok((lib, path.clone())),
            Err(err) => {
                let candidate_path = Path::new(path);
                if candidate_path.is_file() {
                    preload_elf_dependencies(candidate_path, search_dirs, visited, preloaded);
                    match open_library_raw(path) {
                        Ok(lib) => return Ok((lib, path.clone())),
                        Err(retry_err) => {
                            let msg = format!("{path}: {retry_err}");
                            if first_existing_err.is_none() {
                                first_existing_err = Some(msg.clone());
                            }
                            last_err = msg;
                        }
                    }
                } else {
                    last_err = err.to_string();
                }
            }
        }
    }
    let message = first_existing_err.unwrap_or(last_err);
    Err(CannError::LibraryLoad {
        lib: soname.to_string(),
        message: format!("{message} (tried: {})", candidates.join(", ")),
    })
}

unsafe fn load_required<T: Copy>(
    lib: &Library,
    lib_name: &'static str,
    symbol_cstr: &'static [u8],
    symbol_name: &'static str,
) -> CannResult<T> {
    lib.get::<T>(symbol_cstr)
        .map(|sym| *sym)
        .map_err(|_| CannError::MissingSymbol {
            lib: lib_name,
            symbol: symbol_name,
        })
}

unsafe fn load_optional<T: Copy>(lib: &Library, symbol_cstr: &'static [u8]) -> Option<T> {
    lib.get::<T>(symbol_cstr).ok().map(|sym| *sym)
}

unsafe fn has_symbol(lib: &Library, symbol_cstr: &'static [u8]) -> bool {
    lib.get::<*const c_void>(symbol_cstr).is_ok()
}

unsafe fn load_op_pair<W: Copy>(
    lib: &Library,
    ws_sym: &'static [u8],
    exec_sym: &'static [u8],
) -> Option<AclnnOpPair<W>> {
    let get_ws = load_optional::<W>(lib, ws_sym)?;
    let exec = load_optional::<AclnnExecFn>(lib, exec_sym)?;
    Some(AclnnOpPair { get_ws, exec })
}

impl CannLibraries {
    /// Sets `ASCEND_COREDUMP_SIGNAL=none` (if not already set) and dynamically loads the CANN 9.2.1
    /// shared libraries. Must be called under `ACL_PROCESS_LOCK` to avoid concurrent env mutation.
    pub(crate) fn load() -> CannResult<Arc<Self>> {
        // Mandatory signal safety guard BEFORE dlopen so Ascend driver never hijacks Rust signals.
        if std::env::var_os("ASCEND_COREDUMP_SIGNAL").as_deref() != Some(OsStr::new("none")) {
            std::env::set_var("ASCEND_COREDUMP_SIGNAL", "none");
        }

        // SAFETY: Libraries are loaded in exact dependency order (`libascendcl` -> `libnnopbase` ->
        // `libopapi`) with `RTLD_NOW | RTLD_GLOBAL` on Unix, and kept alive for the entire lifetime
        // of all extracted function pointers inside `Self`.
        let roots = discover_cann_roots();
        let arch_dir = if cfg!(target_arch = "x86_64") {
            "x86_64-linux"
        } else {
            "aarch64-linux"
        };
        let opp_arch = if cfg!(target_arch = "x86_64") {
            "x86_64"
        } else {
            "aarch64"
        };
        if let Some(env_info) = infer_cann_env(&[], &roots) {
            set_env_if_unset("ASCEND_HOME_PATH", &env_info.cann_root);
            set_env_if_unset("ASCEND_TOOLKIT_HOME", &env_info.cann_root);
            if let Some(ref opp) = env_info.opp_path {
                set_env_if_unset("ASCEND_OPP_PATH", opp);
            }
            if let Some(ref aicpu) = env_info.aicpu_path {
                set_env_if_unset("ASCEND_AICPU_PATH", aicpu);
            }
        }
        let search_dirs = dependency_search_dirs(&roots, arch_dir, opp_arch);
        let mut visited_deps = HashSet::new();
        let mut preloaded_deps = Vec::new();
        unsafe {
            let (ascendcl, ascendcl_path) = load_library(
                LIB_ASCENDCL,
                &roots,
                arch_dir,
                opp_arch,
                &search_dirs,
                &mut visited_deps,
                &mut preloaded_deps,
            )?;
            let (nnopbase, nnopbase_path) = load_library(
                LIB_NNOPBASE,
                &roots,
                arch_dir,
                opp_arch,
                &search_dirs,
                &mut visited_deps,
                &mut preloaded_deps,
            )?;
            let (opapi, opapi_path) = load_library(
                LIB_OPAPI,
                &roots,
                arch_dir,
                opp_arch,
                &search_dirs,
                &mut visited_deps,
                &mut preloaded_deps,
            )?;

            // When LD_LIBRARY_PATH is empty (`env -i` zero-set_env.sh mode), aclInit dlopens
            // runtime backend plugins that are not listed in DT_NEEDED.
            if !preloaded_deps.is_empty() {
                preload_named_sonames(
                    &[
                        "libruntime_common.so",
                        "libruntime_v100.so",
                        "libruntime_v200.so",
                        "libruntime_v300.so",
                        "libruntime.so",
                        "libtsdclient.so",
                        "libascend_hal.so",
                    ],
                    &search_dirs,
                    &mut visited_deps,
                    &mut preloaded_deps,
                );
            }

            let inferred = infer_cann_env(
                &[
                    ascendcl_path.as_str(),
                    nnopbase_path.as_str(),
                    opapi_path.as_str(),
                ],
                &roots,
            );
            let cann_root = if let Some(ref env_info) = inferred {
                set_env_if_unset("ASCEND_HOME_PATH", &env_info.cann_root);
                set_env_if_unset("ASCEND_TOOLKIT_HOME", &env_info.cann_root);
                if let Some(ref opp) = env_info.opp_path {
                    set_env_if_unset("ASCEND_OPP_PATH", opp);
                }
                if let Some(ref aicpu) = env_info.aicpu_path {
                    set_env_if_unset("ASCEND_AICPU_PATH", aicpu);
                }
                Some(env_info.cann_root.to_string_lossy().into_owned())
            } else {
                None
            };
            let loaded_libraries = LoadedLibraries {
                ascendcl: ascendcl_path,
                nnopbase: nnopbase_path,
                opapi: opapi_path,
                cann_root,
            };

            let runtime = RuntimeFns {
                acl_init: load_required(&ascendcl, LIB_ASCENDCL, b"aclInit\0", "aclInit")?,
                acl_finalize: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclFinalize\0",
                    "aclFinalize",
                )?,
                aclrt_get_device_count: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtGetDeviceCount\0",
                    "aclrtGetDeviceCount",
                )?,
                aclrt_set_device: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtSetDevice\0",
                    "aclrtSetDevice",
                )?,
                aclrt_reset_device: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtResetDevice\0",
                    "aclrtResetDevice",
                )?,
                aclrt_create_stream: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtCreateStream\0",
                    "aclrtCreateStream",
                )?,
                aclrt_destroy_stream: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtDestroyStream\0",
                    "aclrtDestroyStream",
                )?,
                aclrt_synchronize_stream: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtSynchronizeStream\0",
                    "aclrtSynchronizeStream",
                )?,
                aclrt_create_event: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtCreateEvent\0",
                    "aclrtCreateEvent",
                )?,
                aclrt_destroy_event: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtDestroyEvent\0",
                    "aclrtDestroyEvent",
                )?,
                aclrt_record_event: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtRecordEvent\0",
                    "aclrtRecordEvent",
                )?,
                aclrt_synchronize_event: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtSynchronizeEvent\0",
                    "aclrtSynchronizeEvent",
                )?,
                aclrt_stream_wait_event: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtStreamWaitEvent\0",
                    "aclrtStreamWaitEvent",
                )?,
                aclrt_event_elapsed_time: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtEventElapsedTime\0",
                    "aclrtEventElapsedTime",
                )?,
                aclrt_malloc: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMalloc\0",
                    "aclrtMalloc",
                )?,
                aclrt_free: load_required(&ascendcl, LIB_ASCENDCL, b"aclrtFree\0", "aclrtFree")?,
                aclrt_malloc_host: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMallocHost\0",
                    "aclrtMallocHost",
                )?,
                aclrt_free_host: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtFreeHost\0",
                    "aclrtFreeHost",
                )?,
                aclrt_memcpy: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMemcpy\0",
                    "aclrtMemcpy",
                )?,
                aclrt_memcpy_async: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMemcpyAsync\0",
                    "aclrtMemcpyAsync",
                )?,
                aclrt_memcpy_2d_async: load_optional(&ascendcl, b"aclrtMemcpy2dAsync\0"),
                aclrt_memset: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMemset\0",
                    "aclrtMemset",
                )?,
                aclrt_memset_async: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMemsetAsync\0",
                    "aclrtMemsetAsync",
                )?,
                aclrt_get_mem_info: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtGetMemInfo\0",
                    "aclrtGetMemInfo",
                )?,
                aclrt_get_soc_name: load_optional(&ascendcl, b"aclrtGetSocName\0"),
                acl_get_recent_err_msg: load_optional(&ascendcl, b"aclGetRecentErrMsg\0"),
            };

            let graph = (|| {
                Some(GraphFns {
                    capture_begin: load_optional(&ascendcl, b"aclmdlRICaptureBegin\0")?,
                    capture_end: load_optional(&ascendcl, b"aclmdlRICaptureEnd\0")?,
                    execute_async: load_optional(&ascendcl, b"aclmdlRIExecuteAsync\0")?,
                    execute: load_optional(&ascendcl, b"aclmdlRIExecute\0")?,
                    destroy: load_optional(&ascendcl, b"aclmdlRIDestroy\0")?,
                })
            })();

            let meta = MetaFns {
                acl_create_tensor: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclCreateTensor\0",
                    "aclCreateTensor",
                )?,
                acl_destroy_tensor: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclDestroyTensor\0",
                    "aclDestroyTensor",
                )?,
                acl_create_scalar: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclCreateScalar\0",
                    "aclCreateScalar",
                )?,
                acl_destroy_scalar: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclDestroyScalar\0",
                    "aclDestroyScalar",
                )?,
                acl_create_int_array: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclCreateIntArray\0",
                    "aclCreateIntArray",
                )?,
                acl_destroy_int_array: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclDestroyIntArray\0",
                    "aclDestroyIntArray",
                )?,
                acl_create_tensor_list: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclCreateTensorList\0",
                    "aclCreateTensorList",
                )?,
                acl_destroy_tensor_list: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclDestroyTensorList\0",
                    "aclDestroyTensorList",
                )?,
                acl_destroy_op_executor: load_optional(&opapi, b"aclDestroyAclOpExecutor\0")
                    .or_else(|| load_optional(&nnopbase, b"aclDestroyAclOpExecutor\0")),
            };

            let aclnn = AclnnFns {
                mm: load_op_pair(&opapi, b"aclnnMmGetWorkspaceSize\0", b"aclnnMm\0"),
                matmul: load_op_pair(&opapi, b"aclnnMatmulGetWorkspaceSize\0", b"aclnnMatmul\0"),
                bmm: load_op_pair(
                    &opapi,
                    b"aclnnBatchMatMulGetWorkspaceSize\0",
                    b"aclnnBatchMatMul\0",
                ),
                rms_norm: load_op_pair(
                    &opapi,
                    b"aclnnRmsNormGetWorkspaceSize\0",
                    b"aclnnRmsNorm\0",
                ),
                add_rms_norm: load_op_pair(
                    &opapi,
                    b"aclnnAddRmsNormGetWorkspaceSize\0",
                    b"aclnnAddRmsNorm\0",
                ),
                rotary_pos_emb: load_op_pair(
                    &opapi,
                    b"aclnnRotaryPositionEmbeddingGetWorkspaceSize\0",
                    b"aclnnRotaryPositionEmbedding\0",
                ),
                silu: load_op_pair(&opapi, b"aclnnSiluGetWorkspaceSize\0", b"aclnnSilu\0"),
                mul: load_op_pair(&opapi, b"aclnnMulGetWorkspaceSize\0", b"aclnnMul\0"),
                muls: load_op_pair(&opapi, b"aclnnMulsGetWorkspaceSize\0", b"aclnnMuls\0"),
                add: load_op_pair(&opapi, b"aclnnAddGetWorkspaceSize\0", b"aclnnAdd\0"),
                inplace_add: load_op_pair(
                    &opapi,
                    b"aclnnInplaceAddGetWorkspaceSize\0",
                    b"aclnnInplaceAdd\0",
                ),
                sub: load_op_pair(&opapi, b"aclnnSubGetWorkspaceSize\0", b"aclnnSub\0"),
                div: load_op_pair(&opapi, b"aclnnDivGetWorkspaceSize\0", b"aclnnDiv\0"),
                softmax: load_op_pair(&opapi, b"aclnnSoftmaxGetWorkspaceSize\0", b"aclnnSoftmax\0"),
                cast: load_op_pair(&opapi, b"aclnnCastGetWorkspaceSize\0", b"aclnnCast\0"),
                embedding: load_op_pair(
                    &opapi,
                    b"aclnnEmbeddingGetWorkspaceSize\0",
                    b"aclnnEmbedding\0",
                ),
                inplace_copy: load_op_pair(
                    &opapi,
                    b"aclnnInplaceCopyGetWorkspaceSize\0",
                    b"aclnnInplaceCopy\0",
                ),
                sigmoid: load_op_pair(&opapi, b"aclnnSigmoidGetWorkspaceSize\0", b"aclnnSigmoid\0"),
                softplus: load_op_pair(
                    &opapi,
                    b"aclnnSoftplusGetWorkspaceSize\0",
                    b"aclnnSoftplus\0",
                ),
                exp: load_op_pair(&opapi, b"aclnnExpGetWorkspaceSize\0", b"aclnnExp\0"),
                rsqrt: load_op_pair(&opapi, b"aclnnRsqrtGetWorkspaceSize\0", b"aclnnRsqrt\0"),
                argmax: load_op_pair(&opapi, b"aclnnArgMaxGetWorkspaceSize\0", b"aclnnArgMax\0"),
                prompt_flash_attention_v3: load_op_pair(
                    &opapi,
                    b"aclnnPromptFlashAttentionV3GetWorkspaceSize\0",
                    b"aclnnPromptFlashAttentionV3\0",
                ),
                incre_flash_attention_v4: load_op_pair(
                    &opapi,
                    b"aclnnIncreFlashAttentionV4GetWorkspaceSize\0",
                    b"aclnnIncreFlashAttentionV4\0",
                ),
                weight_quant_batch_matmul_v2: load_op_pair(
                    &opapi,
                    b"aclnnWeightQuantBatchMatmulV2GetWorkspaceSize\0",
                    b"aclnnWeightQuantBatchMatmulV2\0",
                ),
                weight_quant_batch_matmul_v3: load_op_pair(
                    &opapi,
                    b"aclnnWeightQuantBatchMatmulV3GetWorkspaceSize\0",
                    b"aclnnWeightQuantBatchMatmulV3\0",
                ),
                causal_conv1d_fn: load_op_pair(
                    &opapi,
                    b"aclnnCausalConv1dFnGetWorkspaceSize\0",
                    b"aclnnCausalConv1dFn\0",
                ),
                causal_conv1d_update: load_op_pair(
                    &opapi,
                    b"aclnnCausalConv1dUpdateGetWorkspaceSize\0",
                    b"aclnnCausalConv1dUpdate\0",
                ),
                chunk_gated_delta_rule: load_op_pair(
                    &opapi,
                    b"aclnnChunkGatedDeltaRuleGetWorkspaceSize\0",
                    b"aclnnChunkGatedDeltaRule\0",
                ),
                recurrent_gated_delta_rule: load_op_pair(
                    &opapi,
                    b"aclnnRecurrentGatedDeltaRuleGetWorkspaceSize\0",
                    b"aclnnRecurrentGatedDeltaRule\0",
                ),
                calculate_matmul_weight_size_v2: load_optional(
                    &opapi,
                    b"aclnnCalculateMatmulWeightSizeV2\0",
                ),
                trans_matmul_weight: load_op_pair(
                    &opapi,
                    b"aclnnTransMatmulWeightGetWorkspaceSize\0",
                    b"aclnnTransMatmulWeight\0",
                ),
                matmul_weight_nz: load_op_pair(
                    &opapi,
                    b"aclnnMatmulWeightNzGetWorkspaceSize\0",
                    b"aclnnMatmulWeightNz\0",
                ),
                weight_quant_batch_matmul_nz: load_op_pair(
                    &opapi,
                    b"aclnnWeightQuantBatchMatmulNzGetWorkspaceSize\0",
                    b"aclnnWeightQuantBatchMatmulNz\0",
                ),
                moe_gating_top_k_softmax_v2: load_op_pair(
                    &opapi,
                    b"aclnnMoeGatingTopKSoftmaxV2GetWorkspaceSize\0",
                    b"aclnnMoeGatingTopKSoftmaxV2\0",
                ),
                grouped_matmul_v4: load_op_pair(
                    &opapi,
                    b"aclnnGroupedMatmulV4GetWorkspaceSize\0",
                    b"aclnnGroupedMatmulV4\0",
                ),
                swi_glu: load_op_pair(&opapi, b"aclnnSwiGluGetWorkspaceSize\0", b"aclnnSwiGlu\0"),
                grouped_matmul_weight_nz: load_op_pair(
                    &opapi,
                    b"aclnnGroupedMatmulWeightNzGetWorkspaceSize\0",
                    b"aclnnGroupedMatmulWeightNz\0",
                ),
                log: load_op_pair(&opapi, b"aclnnLogGetWorkspaceSize\0", b"aclnnLog\0"),
                sin: load_op_pair(&opapi, b"aclnnSinGetWorkspaceSize\0", b"aclnnSin\0"),
                cos: load_op_pair(&opapi, b"aclnnCosGetWorkspaceSize\0", b"aclnnCos\0"),
                abs: load_op_pair(&opapi, b"aclnnAbsGetWorkspaceSize\0", b"aclnnAbs\0"),
                neg: load_op_pair(&opapi, b"aclnnNegGetWorkspaceSize\0", b"aclnnNeg\0"),
                reciprocal: load_op_pair(
                    &opapi,
                    b"aclnnReciprocalGetWorkspaceSize\0",
                    b"aclnnReciprocal\0",
                ),
                sqrt: load_op_pair(&opapi, b"aclnnSqrtGetWorkspaceSize\0", b"aclnnSqrt\0"),
                gelu: load_op_pair(&opapi, b"aclnnGeluGetWorkspaceSize\0", b"aclnnGelu\0"),
                erf: load_op_pair(&opapi, b"aclnnErfGetWorkspaceSize\0", b"aclnnErf\0"),
                relu: load_op_pair(&opapi, b"aclnnReluGetWorkspaceSize\0", b"aclnnRelu\0"),
                tanh: load_op_pair(&opapi, b"aclnnTanhGetWorkspaceSize\0", b"aclnnTanh\0"),
                floor: load_op_pair(&opapi, b"aclnnFloorGetWorkspaceSize\0", b"aclnnFloor\0"),
                ceil: load_op_pair(&opapi, b"aclnnCeilGetWorkspaceSize\0", b"aclnnCeil\0"),
                round: load_op_pair(&opapi, b"aclnnRoundGetWorkspaceSize\0", b"aclnnRound\0"),
                sign: load_op_pair(&opapi, b"aclnnSignGetWorkspaceSize\0", b"aclnnSign\0"),
                min_all: load_op_pair(&opapi, b"aclnnMinGetWorkspaceSize\0", b"aclnnMin\0"),
                max_all: load_op_pair(&opapi, b"aclnnMaxGetWorkspaceSize\0", b"aclnnMax\0"),
                maximum: load_op_pair(
                    &opapi,
                    b"aclnnMaximumGetWorkspaceSize\0",
                    b"aclnnMaximum\0",
                ),
                minimum: load_op_pair(
                    &opapi,
                    b"aclnnMinimumGetWorkspaceSize\0",
                    b"aclnnMinimum\0",
                ),
                eq_tensor: load_op_pair(
                    &opapi,
                    b"aclnnEqTensorGetWorkspaceSize\0",
                    b"aclnnEqTensor\0",
                ),
                ne_tensor: load_op_pair(
                    &opapi,
                    b"aclnnNeTensorGetWorkspaceSize\0",
                    b"aclnnNeTensor\0",
                ),
                le_tensor: load_op_pair(
                    &opapi,
                    b"aclnnLeTensorGetWorkspaceSize\0",
                    b"aclnnLeTensor\0",
                ),
                ge_tensor: load_op_pair(
                    &opapi,
                    b"aclnnGeTensorGetWorkspaceSize\0",
                    b"aclnnGeTensor\0",
                ),
                lt_tensor: load_op_pair(
                    &opapi,
                    b"aclnnLtTensorGetWorkspaceSize\0",
                    b"aclnnLtTensor\0",
                ),
                gt_tensor: load_op_pair(
                    &opapi,
                    b"aclnnGtTensorGetWorkspaceSize\0",
                    b"aclnnGtTensor\0",
                ),
                reduce_sum: load_op_pair(
                    &opapi,
                    b"aclnnReduceSumGetWorkspaceSize\0",
                    b"aclnnReduceSum\0",
                ),
                amin: load_op_pair(&opapi, b"aclnnAminGetWorkspaceSize\0", b"aclnnAmin\0"),
                amax: load_op_pair(&opapi, b"aclnnAmaxGetWorkspaceSize\0", b"aclnnAmax\0"),
                min_dim: load_op_pair(&opapi, b"aclnnMinDimGetWorkspaceSize\0", b"aclnnMinDim\0"),
                max_dim: load_op_pair(&opapi, b"aclnnMaxDimGetWorkspaceSize\0", b"aclnnMaxDim\0"),
                argmin: load_op_pair(&opapi, b"aclnnArgMinGetWorkspaceSize\0", b"aclnnArgMin\0"),
                s_where: load_op_pair(&opapi, b"aclnnSWhereGetWorkspaceSize\0", b"aclnnSWhere\0"),
                adds: load_op_pair(&opapi, b"aclnnAddsGetWorkspaceSize\0", b"aclnnAdds\0"),
                pow_tensor_scalar: load_op_pair(
                    &opapi,
                    b"aclnnPowTensorScalarGetWorkspaceSize\0",
                    b"aclnnPowTensorScalar\0",
                ),
                elu: load_op_pair(&opapi, b"aclnnEluGetWorkspaceSize\0", b"aclnnElu\0"),
                inplace_fill_scalar: load_op_pair(
                    &opapi,
                    b"aclnnInplaceFillScalarGetWorkspaceSize\0",
                    b"aclnnInplaceFillScalar\0",
                ),
                index_select: load_op_pair(
                    &opapi,
                    b"aclnnIndexSelectGetWorkspaceSize\0",
                    b"aclnnIndexSelect\0",
                ),
                gather: load_op_pair(&opapi, b"aclnnGatherGetWorkspaceSize\0", b"aclnnGather\0"),
                inplace_scatter: load_op_pair(
                    &opapi,
                    b"aclnnInplaceScatterGetWorkspaceSize\0",
                    b"aclnnInplaceScatter\0",
                ),
                scatter: load_op_pair(
                    &opapi,
                    b"aclnnScatterGetWorkspaceSize\0",
                    b"aclnnScatter\0",
                ),
                scatter_add: load_op_pair(
                    &opapi,
                    b"aclnnScatterAddGetWorkspaceSize\0",
                    b"aclnnScatterAdd\0",
                ),
                index_add: load_op_pair(
                    &opapi,
                    b"aclnnIndexAddGetWorkspaceSize\0",
                    b"aclnnIndexAdd\0",
                ),
                convolution: load_op_pair(
                    &opapi,
                    b"aclnnConvolutionGetWorkspaceSize\0",
                    b"aclnnConvolution\0",
                ),
                avg_pool2d: load_op_pair(
                    &opapi,
                    b"aclnnAvgPool2dGetWorkspaceSize\0",
                    b"aclnnAvgPool2d\0",
                ),
                max_pool2d_with_indices: load_op_pair(
                    &opapi,
                    b"aclnnMaxPool2dWithIndicesGetWorkspaceSize\0",
                    b"aclnnMaxPool2dWithIndices\0",
                ),
                upsample_nearest_1d: load_op_pair(
                    &opapi,
                    b"aclnnUpsampleNearest1dGetWorkspaceSize\0",
                    b"aclnnUpsampleNearest1d\0",
                ),
                upsample_nearest_2d: load_op_pair(
                    &opapi,
                    b"aclnnUpsampleNearest2dGetWorkspaceSize\0",
                    b"aclnnUpsampleNearest2d\0",
                ),
                upsample_bilinear_2d: load_op_pair(
                    &opapi,
                    b"aclnnUpsampleBilinear2dGetWorkspaceSize\0",
                    b"aclnnUpsampleBilinear2d\0",
                ),
                inplace_uniform: load_op_pair(
                    &opapi,
                    b"aclnnInplaceUniformGetWorkspaceSize\0",
                    b"aclnnInplaceUniform\0",
                ),
                inplace_normal: load_op_pair(
                    &opapi,
                    b"aclnnInplaceNormalGetWorkspaceSize\0",
                    b"aclnnInplaceNormal\0",
                ),
            };

            let probe_950 = Probe950Flags {
                has_dynamic_quant: has_symbol(&opapi, b"aclnnDynamicQuantGetWorkspaceSize\0"),
                has_quant_batch_matmul_v3: has_symbol(
                    &opapi,
                    b"aclnnQuantBatchMatmulV3GetWorkspaceSize\0",
                ),
                has_quant_matmul_v4: has_symbol(&opapi, b"aclnnQuantMatmulV4GetWorkspaceSize\0"),
                has_add_rms_norm_dynamic_mx_quant: has_symbol(
                    &opapi,
                    b"aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize\0",
                ),
                has_swiglu_mx_quant: has_symbol(&opapi, b"aclnnSwigluMxQuantGetWorkspaceSize\0"),
                has_grouped_matmul_mx_quant: has_symbol(
                    &opapi,
                    b"aclnnGroupedMatmulActivationQuantWeightNzGetWorkspaceSize\0",
                ) || has_symbol(
                    &opapi,
                    b"aclnnGroupedMatmulSwigluQuantV2GetWorkspaceSize\0",
                ),
            };

            Ok(Arc::new(Self {
                runtime,
                graph,
                meta,
                aclnn,
                probe_950,
                loaded_libraries,
                _opapi: opapi,
                _nnopbase: nnopbase,
                _ascendcl: ascendcl,
                _preloaded_deps: preloaded_deps,
            }))
        }
    }

    pub(crate) fn probe_symbols(&self) -> SymbolReport {
        let has_calc_weight_size_v2 = self.aclnn.calculate_matmul_weight_size_v2.is_some();
        let has_trans_weight_op = self.aclnn.trans_matmul_weight.is_some();
        let has_trans_matmul_weight = has_calc_weight_size_v2 && has_trans_weight_op;
        let has_matmul_weight_nz = self.aclnn.matmul_weight_nz.is_some();
        let has_weight_quant_batch_matmul_nz = self.aclnn.weight_quant_batch_matmul_nz.is_some();
        let has_moe_gating_top_k_softmax_v2 = self.aclnn.moe_gating_top_k_softmax_v2.is_some();
        let has_grouped_matmul_v4 = self.aclnn.grouped_matmul_v4.is_some();
        let has_swi_glu = self.aclnn.swi_glu.is_some();
        let has_grouped_matmul_weight_nz = self.aclnn.grouped_matmul_weight_nz.is_some();

        SymbolReport {
            acl_graph: self.graph.is_some(),
            has_trans_matmul_weight,
            has_matmul_weight_nz,
            has_weight_quant_batch_matmul_nz,
            has_moe_gating_top_k_softmax_v2,
            has_grouped_matmul_v4,
            has_swi_glu,
            has_grouped_matmul_weight_nz,
            has_dynamic_quant: self.probe_950.has_dynamic_quant,
            has_quant_batch_matmul_v3: self.probe_950.has_quant_batch_matmul_v3,
            has_quant_matmul_v4: self.probe_950.has_quant_matmul_v4,
            has_add_rms_norm_dynamic_mx_quant: self.probe_950.has_add_rms_norm_dynamic_mx_quant,
            has_swiglu_mx_quant: self.probe_950.has_swiglu_mx_quant,
            has_grouped_matmul_mx_quant: self.probe_950.has_grouped_matmul_mx_quant,
            ops: vec![
                ("aclnnMm", self.aclnn.mm.is_some()),
                ("aclnnMatmul", self.aclnn.matmul.is_some()),
                ("aclnnBatchMatMul", self.aclnn.bmm.is_some()),
                ("aclnnRmsNorm", self.aclnn.rms_norm.is_some()),
                ("aclnnAddRmsNorm", self.aclnn.add_rms_norm.is_some()),
                (
                    "aclnnRotaryPositionEmbedding",
                    self.aclnn.rotary_pos_emb.is_some(),
                ),
                ("aclnnSilu", self.aclnn.silu.is_some()),
                ("aclnnMul", self.aclnn.mul.is_some()),
                ("aclnnMuls", self.aclnn.muls.is_some()),
                ("aclnnAdd", self.aclnn.add.is_some()),
                ("aclnnInplaceAdd", self.aclnn.inplace_add.is_some()),
                ("aclnnSub", self.aclnn.sub.is_some()),
                ("aclnnDiv", self.aclnn.div.is_some()),
                ("aclnnSoftmax", self.aclnn.softmax.is_some()),
                ("aclnnCast", self.aclnn.cast.is_some()),
                ("aclnnEmbedding", self.aclnn.embedding.is_some()),
                ("aclnnInplaceCopy", self.aclnn.inplace_copy.is_some()),
                ("aclnnSigmoid", self.aclnn.sigmoid.is_some()),
                ("aclnnSoftplus", self.aclnn.softplus.is_some()),
                ("aclnnExp", self.aclnn.exp.is_some()),
                ("aclnnRsqrt", self.aclnn.rsqrt.is_some()),
                ("aclnnArgMax", self.aclnn.argmax.is_some()),
                (
                    "aclnnPromptFlashAttentionV3",
                    self.aclnn.prompt_flash_attention_v3.is_some(),
                ),
                (
                    "aclnnIncreFlashAttentionV4",
                    self.aclnn.incre_flash_attention_v4.is_some(),
                ),
                (
                    "aclnnWeightQuantBatchMatmulV2",
                    self.aclnn.weight_quant_batch_matmul_v2.is_some(),
                ),
                (
                    "aclnnWeightQuantBatchMatmulV3",
                    self.aclnn.weight_quant_batch_matmul_v3.is_some(),
                ),
                ("aclnnCausalConv1dFn", self.aclnn.causal_conv1d_fn.is_some()),
                (
                    "aclnnCausalConv1dUpdate",
                    self.aclnn.causal_conv1d_update.is_some(),
                ),
                (
                    "aclnnChunkGatedDeltaRule",
                    self.aclnn.chunk_gated_delta_rule.is_some(),
                ),
                (
                    "aclnnRecurrentGatedDeltaRule",
                    self.aclnn.recurrent_gated_delta_rule.is_some(),
                ),
                (
                    "aclnnCalculateMatmulWeightSizeV2",
                    has_calc_weight_size_v2,
                ),
                ("aclnnTransMatmulWeight", has_trans_weight_op),
                ("aclnnMatmulWeightNz", has_matmul_weight_nz),
                (
                    "aclnnWeightQuantBatchMatmulNz",
                    has_weight_quant_batch_matmul_nz,
                ),
                (
                    "aclnnMoeGatingTopKSoftmaxV2",
                    has_moe_gating_top_k_softmax_v2,
                ),
                ("aclnnGroupedMatmulV4", has_grouped_matmul_v4),
                ("aclnnSwiGlu", has_swi_glu),
                ("aclnnGroupedMatmulWeightNz", has_grouped_matmul_weight_nz),
                ("aclnnLog", self.aclnn.log.is_some()),
                ("aclnnSin", self.aclnn.sin.is_some()),
                ("aclnnCos", self.aclnn.cos.is_some()),
                ("aclnnAbs", self.aclnn.abs.is_some()),
                ("aclnnNeg", self.aclnn.neg.is_some()),
                ("aclnnReciprocal", self.aclnn.reciprocal.is_some()),
                ("aclnnSqrt", self.aclnn.sqrt.is_some()),
                ("aclnnGelu", self.aclnn.gelu.is_some()),
                ("aclnnErf", self.aclnn.erf.is_some()),
                ("aclnnRelu", self.aclnn.relu.is_some()),
                ("aclnnTanh", self.aclnn.tanh.is_some()),
                ("aclnnFloor", self.aclnn.floor.is_some()),
                ("aclnnCeil", self.aclnn.ceil.is_some()),
                ("aclnnRound", self.aclnn.round.is_some()),
                ("aclnnSign", self.aclnn.sign.is_some()),
                ("aclnnMin", self.aclnn.min_all.is_some()),
                ("aclnnMax", self.aclnn.max_all.is_some()),
                ("aclnnMaximum", self.aclnn.maximum.is_some()),
                ("aclnnMinimum", self.aclnn.minimum.is_some()),
                ("aclnnEqTensor", self.aclnn.eq_tensor.is_some()),
                ("aclnnNeTensor", self.aclnn.ne_tensor.is_some()),
                ("aclnnLeTensor", self.aclnn.le_tensor.is_some()),
                ("aclnnGeTensor", self.aclnn.ge_tensor.is_some()),
                ("aclnnLtTensor", self.aclnn.lt_tensor.is_some()),
                ("aclnnGtTensor", self.aclnn.gt_tensor.is_some()),
                ("aclnnReduceSum", self.aclnn.reduce_sum.is_some()),
                ("aclnnAmin", self.aclnn.amin.is_some()),
                ("aclnnAmax", self.aclnn.amax.is_some()),
                ("aclnnMinDim", self.aclnn.min_dim.is_some()),
                ("aclnnMaxDim", self.aclnn.max_dim.is_some()),
                ("aclnnArgMin", self.aclnn.argmin.is_some()),
                ("aclnnSWhere", self.aclnn.s_where.is_some()),
                ("aclnnAdds", self.aclnn.adds.is_some()),
                (
                    "aclnnPowTensorScalar",
                    self.aclnn.pow_tensor_scalar.is_some(),
                ),
                ("aclnnElu", self.aclnn.elu.is_some()),
                (
                    "aclnnInplaceFillScalar",
                    self.aclnn.inplace_fill_scalar.is_some(),
                ),
                ("aclnnIndexSelect", self.aclnn.index_select.is_some()),
                ("aclnnGather", self.aclnn.gather.is_some()),
                ("aclnnInplaceScatter", self.aclnn.inplace_scatter.is_some()),
                ("aclnnScatter", self.aclnn.scatter.is_some()),
                ("aclnnScatterAdd", self.aclnn.scatter_add.is_some()),
                ("aclnnIndexAdd", self.aclnn.index_add.is_some()),
                ("aclnnConvolution", self.aclnn.convolution.is_some()),
                ("aclnnAvgPool2d", self.aclnn.avg_pool2d.is_some()),
                (
                    "aclnnMaxPool2dWithIndices",
                    self.aclnn.max_pool2d_with_indices.is_some(),
                ),
                (
                    "aclnnUpsampleNearest1d",
                    self.aclnn.upsample_nearest_1d.is_some(),
                ),
                (
                    "aclnnUpsampleNearest2d",
                    self.aclnn.upsample_nearest_2d.is_some(),
                ),
                (
                    "aclnnUpsampleBilinear2d",
                    self.aclnn.upsample_bilinear_2d.is_some(),
                ),
                ("aclnnInplaceUniform", self.aclnn.inplace_uniform.is_some()),
                ("aclnnInplaceNormal", self.aclnn.inplace_normal.is_some()),
            ],
        }
    }
}
