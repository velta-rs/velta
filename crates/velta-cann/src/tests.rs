use proptest::prelude::*;

use crate::aclnn::{
    prepare_trans_matmul_weight_desc, require_fractal_nz, validate_avg_pool2d_args,
    validate_convolution_args, validate_grouped_matmul_v4_args,
    validate_grouped_matmul_weight_nz_args, validate_incre_flash_attention_v4_paged,
    validate_matmul_weight_shape, validate_max_pool2d_args, validate_moe_gating_args,
    validate_swi_glu_args, validate_upsample_args,
};
use crate::arena::{align_up, WEIGHT_ALIGN_BYTES};
use crate::ffi::abi;
use crate::ffi::loader::{
    candidate_library_paths, candidate_library_paths_with, discover_cann_roots_with,
    infer_cann_env,
};
use crate::runtime::{validate_2d_copy_bounds, validate_pinned_copy_bounds};
use crate::{
    classify_soc_family, create_mock_buffer_for_test, AclGraph, CannError, CannRuntime,
    CaptureMode, DType, DeviceBuffer, Event, Format, HardwareProfile, HostPinnedBuf,
    LoadedLibraries, MemInfo, Scalar, SocFamily, Stream, SymbolReport, TensorView, WeightArena,
    WorkspaceArena,
};

#[test]
fn types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CannRuntime>();
    assert_send_sync::<DeviceBuffer>();
    assert_send_sync::<HostPinnedBuf>();
    assert_send_sync::<Stream>();
    assert_send_sync::<Event>();
    assert_send_sync::<WeightArena>();
    assert_send_sync::<WorkspaceArena>();
    assert_send_sync::<TensorView>();
    assert_send_sync::<AclGraph>();
    assert_send_sync::<MemInfo>();
    assert_send_sync::<SymbolReport>();
    assert_send_sync::<SocFamily>();
    assert_send_sync::<HardwareProfile>();
    assert_send_sync::<Scalar>();
    assert_send_sync::<LoadedLibraries>();
}

#[test]
fn verified_cann_921_enum_values() {
    assert_eq!(DType::F32.to_acl(), 0);
    assert_eq!(DType::F16.to_acl(), 1);
    assert_eq!(DType::I8.to_acl(), 2);
    assert_eq!(DType::I16.to_acl(), 6);
    assert_eq!(DType::I32.to_acl(), 3);
    assert_eq!(DType::U8.to_acl(), 4);
    assert_eq!(DType::U32.to_acl(), 8);
    assert_eq!(DType::I64.to_acl(), 9);
    assert_eq!(DType::F64.to_acl(), 11);
    assert_eq!(DType::Bool.to_acl(), 12);
    assert_eq!(DType::BF16.to_acl(), 27);
    assert_eq!(DType::I4.to_acl(), 29);
    assert_eq!(DType::F8E4M3FN.to_acl(), 36);
    assert_eq!(DType::F8E8M0.to_acl(), 37);
    assert_eq!(DType::F4E2M1.to_acl(), 40);

    assert_eq!(Format::Nchw.to_acl(), 0);
    assert_eq!(Format::Nd.to_acl(), 2);
    assert_eq!(Format::FractalNz.to_acl(), 29);
    assert_eq!(Format::Ncl.to_acl(), 47);

    assert_eq!(CaptureMode::Global.to_acl(), 0);
    assert_eq!(CaptureMode::ThreadLocal.to_acl(), 1);
    assert_eq!(CaptureMode::Relaxed.to_acl(), 2);

    // Additional verified constants in ffi::abi
    assert_eq!(abi::ACL_MEMCPY_HOST_TO_HOST, 0);
    assert_eq!(abi::ACL_MEMCPY_HOST_TO_DEVICE, 1);
    assert_eq!(abi::ACL_MEMCPY_DEVICE_TO_HOST, 2);
    assert_eq!(abi::ACL_MEMCPY_DEVICE_TO_DEVICE, 3);
    assert_eq!(abi::ACL_MEMCPY_DEFAULT, 4);
    assert_eq!(abi::ACL_MEM_MALLOC_HUGE_FIRST, 0);
    assert_eq!(abi::ACL_MEM_MALLOC_HUGE_ONLY, 1);
    assert_eq!(abi::ACL_MEM_MALLOC_NORMAL_ONLY, 2);
    assert_eq!(abi::ACL_DDR_MEM, 0);
    assert_eq!(abi::ACL_HBM_MEM, 1);
    assert_eq!(abi::ACL_FLOAT8_E4M3FN, 36);
    assert_eq!(abi::ACL_FLOAT8_E8M0, 37);
    assert_eq!(abi::ACL_FLOAT4_E2M1, 40);
}

#[test]
fn dtype_byte_len_exact_including_i4() {
    assert_eq!(DType::F32.byte_len(0), 0);
    assert_eq!(DType::F32.byte_len(10), 40);
    assert_eq!(DType::F16.byte_len(10), 20);
    assert_eq!(DType::BF16.byte_len(10), 20);
    assert_eq!(DType::I8.byte_len(10), 10);
    assert_eq!(DType::I16.byte_len(10), 20);
    assert_eq!(DType::I32.byte_len(10), 40);
    assert_eq!(DType::I64.byte_len(10), 80);
    assert_eq!(DType::U8.byte_len(10), 10);
    assert_eq!(DType::U32.byte_len(10), 40);
    assert_eq!(DType::F64.byte_len(10), 80);
    assert_eq!(DType::Bool.byte_len(10), 10);

    // Packed INT4 (2 elements per byte, ceiling division)
    assert_eq!(DType::I4.byte_len(0), 0);
    assert_eq!(DType::I4.byte_len(1), 1);
    assert_eq!(DType::I4.byte_len(2), 1);
    assert_eq!(DType::I4.byte_len(3), 2);
    assert_eq!(DType::I4.byte_len(4), 2);
    assert_eq!(DType::I4.byte_len(127), 64);
    assert_eq!(DType::I4.byte_len(128), 64);
    assert_eq!(DType::I4.byte_len(usize::MAX), usize::MAX / 2 + 1);

    assert_eq!(DType::F32.checked_byte_len(usize::MAX), None);
    assert_eq!(DType::I64.checked_byte_len(usize::MAX / 4), None);
}

#[test]
fn device_buffer_subslice_and_bounds() {
    let root = create_mock_buffer_for_test(1024);
    assert_eq!(root.byte_len(), 1024);
    assert_eq!(root.byte_offset(), 0);
    assert!(!root.is_empty());

    let mid = root.subslice(256, 512).unwrap();
    assert_eq!(mid.byte_offset(), 256);
    assert_eq!(mid.byte_len(), 512);

    let leaf = mid.subslice(128, 384).unwrap();
    assert_eq!(leaf.byte_offset(), 384);
    assert_eq!(leaf.byte_len(), 384);

    // Zero-length subslice at exact end is valid.
    let end_empty = leaf.subslice(384, 0).unwrap();
    assert_eq!(end_empty.byte_offset(), 768);
    assert!(end_empty.is_empty());

    // Out of bounds & overflow are rejected.
    assert!(matches!(
        mid.subslice(512, 1),
        Err(CannError::OutOfBounds {
            offset: 512,
            len: 1,
            capacity: 512
        })
    ));
    assert!(matches!(
        mid.subslice(usize::MAX, 1),
        Err(CannError::OutOfBounds { .. })
    ));

    // Mock buffer safely refuses raw device pointer extraction.
    assert!(matches!(
        root.slab().device_ptr_at(0, "test"),
        Err(CannError::MockBufferUnsupported { api: "test" })
    ));
}

#[test]
fn weight_arena_alignment_exact_fit_and_oom() {
    let slab = create_mock_buffer_for_test(256 + 100);
    let mut arena = WeightArena::from_buffer(slab);
    assert_eq!(arena.capacity_bytes(), 356);
    assert_eq!(arena.used_bytes(), 0);

    let b0 = arena.alloc(10).unwrap();
    assert_eq!(b0.byte_offset(), 0);
    assert_eq!(b0.byte_len(), 10);
    assert_eq!(arena.used_bytes(), 10);

    // Zero-byte alloc does not disturb cursor and stays 256-byte aligned.
    let bz = arena.alloc(0).unwrap();
    assert_eq!(bz.byte_offset() % WEIGHT_ALIGN_BYTES, 0);
    assert_eq!(bz.byte_len(), 0);
    assert_eq!(arena.used_bytes(), 10);

    // Second alloc aligns start to 256 and fits exact remaining 100 bytes.
    let b1 = arena.alloc(100).unwrap();
    assert_eq!(b1.byte_offset(), 256);
    assert_eq!(b1.byte_len(), 100);
    assert_eq!(arena.used_bytes(), 356);

    // Next non-empty alloc triggers ArenaOom without mutating cursor.
    let err = arena.alloc(1).unwrap_err();
    assert!(matches!(err, CannError::ArenaOom { .. }));
    assert_eq!(arena.used_bytes(), 356);
}

#[test]
fn workspace_arena_reuse_peak_and_zero_extra_allocs() {
    let mut ws = WorkspaceArena::mock_for_test(0).unwrap();
    assert_eq!(ws.capacity_bytes(), 0);
    assert_eq!(ws.peak_bytes(), 0);
    assert_eq!(ws.alloc_count(), 0);

    // Zero request does not allocate.
    ws.ensure(0).unwrap();
    assert_eq!(ws.alloc_count(), 0);

    // First non-zero request allocates (256-byte aligned).
    ws.ensure(300).unwrap();
    assert_eq!(ws.alloc_count(), 1);
    assert_eq!(ws.capacity_bytes(), 512);
    assert_eq!(ws.peak_bytes(), 300);

    // Smaller or equal requests perform ZERO allocations.
    ws.ensure(100).unwrap();
    ws.ensure(512).unwrap();
    assert_eq!(ws.alloc_count(), 1);
    assert_eq!(ws.peak_bytes(), 512);

    // Larger request grows once.
    ws.ensure(1000).unwrap();
    assert_eq!(ws.alloc_count(), 2);
    assert_eq!(ws.capacity_bytes(), 1024);
    assert_eq!(ws.peak_bytes(), 1000);

    // Steady-state calls <= capacity perform ZERO allocations.
    for sz in [0, 64, 512, 1000, 1024] {
        ws.ensure(sz).unwrap();
    }
    assert_eq!(ws.alloc_count(), 2);
    assert_eq!(ws.peak_bytes(), 1024);

    // Pre-warmed arena starts with alloc_count == 1 and never reallocates within capacity.
    let mut pre = WorkspaceArena::mock_for_test(4096).unwrap();
    assert_eq!(pre.alloc_count(), 1);
    assert_eq!(pre.capacity_bytes(), 4096);
    pre.ensure(2048).unwrap();
    pre.ensure(4096).unwrap();
    assert_eq!(pre.alloc_count(), 1);
}

#[test]
fn tensor_view_contiguous_transpose_reshape_and_nz() {
    // 2D BF16 matrix [4, 8] -> 64 bytes
    let buf = create_mock_buffer_for_test(64);
    let tv = TensorView::contiguous(buf.clone(), vec![4, 8], DType::BF16).unwrap();
    assert_eq!(tv.shape, vec![4, 8]);
    assert_eq!(tv.strides, vec![8, 1]);
    assert_eq!(tv.num_elems(), 32);
    assert!(tv.is_contiguous());
    assert_eq!(tv.format, Format::Nd);

    // Transpose 2D is zero-copy and non-contiguous.
    let tr = tv.transpose_2d().unwrap();
    assert_eq!(tr.shape, vec![8, 4]);
    assert_eq!(tr.strides, vec![1, 8]);
    assert_eq!(tr.num_elems(), 32);
    assert!(!tr.is_contiguous());
    let desc_tr = tr.to_ffi_desc().unwrap();
    assert_eq!(desc_tr.storage_dims, vec![4, 8]);

    // Double transpose restores contiguous shape & strides.
    let tr2 = tr.transpose_2d().unwrap();
    assert_eq!(tr2.shape, vec![4, 8]);
    assert_eq!(tr2.strides, vec![8, 1]);
    assert!(tr2.is_contiguous());

    // Reshape fails on non-contiguous transposed view.
    assert!(matches!(
        tr.reshape(vec![32]),
        Err(CannError::InvalidShape(_))
    ));

    // Reshape succeeds on contiguous view and preserves element count.
    let r = tv.reshape(vec![2, 4, 4]).unwrap();
    assert_eq!(r.shape, vec![2, 4, 4]);
    assert_eq!(r.strides, vec![16, 4, 1]);
    assert!(r.is_contiguous());
    assert_eq!(r.num_elems(), 32);

    // Mismatched element count or negative dim rejected.
    assert!(matches!(
        tv.reshape(vec![3, 10]),
        Err(CannError::InvalidShape(_))
    ));
    assert!(matches!(
        tv.reshape(vec![-1, 8]),
        Err(CannError::InvalidShape(_))
    ));

    // Non-2D transpose_2d rejected.
    assert!(matches!(
        r.transpose_2d(),
        Err(CannError::InvalidShape(_))
    ));

    // Undersized buffer rejected.
    let small = create_mock_buffer_for_test(63);
    assert!(matches!(
        TensorView::contiguous(small, vec![4, 8], DType::BF16),
        Err(CannError::OutOfBounds {
            offset: 0,
            len: 64,
            capacity: 63
        })
    ));

    // 0-D scalar and empty tensors.
    let scalar_buf = create_mock_buffer_for_test(4);
    let scalar = TensorView::contiguous(scalar_buf, vec![], DType::F32).unwrap();
    assert_eq!(scalar.num_elems(), 1);
    assert!(scalar.is_contiguous());
    assert!(scalar.strides.is_empty());

    let empty_buf = create_mock_buffer_for_test(0);
    let empty = TensorView::contiguous(empty_buf, vec![0, 16], DType::BF16).unwrap();
    assert_eq!(empty.num_elems(), 0);
    assert!(empty.is_contiguous());

    // 1xN transposed to Nx1 stays contiguous.
    let vec_buf = create_mock_buffer_for_test(16);
    let row = TensorView::contiguous(vec_buf, vec![1, 8], DType::F16).unwrap();
    let col = row.transpose_2d().unwrap();
    assert_eq!(col.shape, vec![8, 1]);
    assert_eq!(col.strides, vec![1, 8]);
    assert!(col.is_contiguous());

    // FractalNZ storage dims & padded size validation.
    let nz_exact = create_mock_buffer_for_test(16 * 32 * 2);
    let nz_tv = TensorView::contiguous(nz_exact, vec![16, 32], DType::F16)
        .unwrap()
        .with_format(Format::FractalNz);
    let nz_desc = nz_tv.to_ffi_desc().unwrap();
    assert_eq!(nz_desc.storage_dims, vec![2, 1, 16, 16]);
    assert_eq!(nz_desc.format_acl, 29);
    // Reshape on FractalNz is rejected.
    assert!(matches!(
        nz_tv.reshape(vec![32, 16]),
        Err(CannError::InvalidShape(_))
    ));

    // Padded NZ shape [17, 32] F16 -> storage [2, 2, 16, 16] = 2048 bytes.
    let nz_under = create_mock_buffer_for_test(17 * 32 * 2);
    let nz_bad = TensorView::contiguous(nz_under, vec![17, 32], DType::F16)
        .unwrap()
        .with_format(Format::FractalNz);
    assert!(matches!(
        nz_bad.to_ffi_desc(),
        Err(CannError::OutOfBounds {
            offset: 0,
            len: 2048,
            capacity: 1088
        })
    ));

    // Strided view validation & 1D storage_dims fallback.
    let strided_buf = create_mock_buffer_for_test(56 * 4);
    let strided = TensorView::with_strides(strided_buf, vec![4, 8], vec![16, 1], DType::F32).unwrap();
    assert!(!strided.is_contiguous());
    let strided_desc = strided.to_ffi_desc().unwrap();
    assert_eq!(strided_desc.storage_dims, vec![56]);

    let too_small_strided = create_mock_buffer_for_test(55 * 4);
    assert!(matches!(
        TensorView::with_strides(too_small_strided, vec![4, 8], vec![16, 1], DType::F32),
        Err(CannError::OutOfBounds {
            offset: 0,
            len: 224,
            capacity: 220
        })
    ));

    // Direct mutation of pub fields is still caught by to_ffi_desc().
    let mut tampered = TensorView::contiguous(buf, vec![4, 8], DType::BF16).unwrap();
    tampered.shape = vec![4, 16];
    assert!(matches!(
        tampered.to_ffi_desc(),
        Err(CannError::OutOfBounds { .. })
    ));
}

#[test]
fn fractal_nz_c0_per_dtype_and_transpose_validation() {
    // Verify exact DaVinci 32-byte fractal line `c0` across all dtypes:
    // F32/I32 -> c0=8, I64 -> c0=4, F16/BF16 -> c0=16, I8/U8/Bool -> c0=32, I4 -> c0=64.
    let cases = [
        (DType::F32, vec![16, 16], vec![2, 1, 16, 8]),
        (DType::I32, vec![16, 16], vec![2, 1, 16, 8]),
        (DType::I64, vec![16, 8], vec![2, 1, 16, 4]),
        (DType::F16, vec![16, 32], vec![2, 1, 16, 16]),
        (DType::BF16, vec![16, 32], vec![2, 1, 16, 16]),
        (DType::I8, vec![16, 64], vec![2, 1, 16, 32]),
        (DType::U8, vec![16, 64], vec![2, 1, 16, 32]),
        (DType::Bool, vec![16, 64], vec![2, 1, 16, 32]),
        (DType::I4, vec![16, 128], vec![2, 1, 16, 64]),
    ];
    for (dtype, shape, expected_storage) in cases {
        let elems = (shape[0] * shape[1]) as usize;
        let buf = create_mock_buffer_for_test(dtype.byte_len(elems));
        let tv = TensorView::contiguous(buf, shape, dtype)
            .unwrap()
            .with_format(Format::FractalNz);
        let desc = tv.to_ffi_desc().unwrap();
        assert_eq!(desc.storage_dims, expected_storage, "dtype={dtype:?}");
    }

    // 2D transposed NZ view preserves physical base shape `[32, 16]` -> `[1, 2, 16, 16]`.
    let buf = create_mock_buffer_for_test(32 * 16 * 2);
    let nz_base = TensorView::contiguous(buf, vec![32, 16], DType::BF16)
        .unwrap()
        .with_format(Format::FractalNz);
    assert_eq!(nz_base.to_ffi_desc().unwrap().storage_dims, vec![1, 2, 16, 16]);
    let nz_t = nz_base.transpose_2d().unwrap();
    assert_eq!(nz_t.shape, vec![16, 32]);
    assert_eq!(nz_t.strides, vec![1, 16]);
    assert_eq!(nz_t.to_ffi_desc().unwrap().storage_dims, vec![1, 2, 16, 16]);

    // Degenerate 2D transpose `[1, 32]` -> `[32, 1]` also preserves physical base `[1, 32]`.
    let row_buf = create_mock_buffer_for_test(2 * 16 * 16 * 2);
    let nz_row = TensorView::contiguous(row_buf, vec![1, 32], DType::F16)
        .unwrap()
        .with_format(Format::FractalNz);
    assert_eq!(nz_row.to_ffi_desc().unwrap().storage_dims, vec![2, 1, 16, 16]);
    let nz_col = nz_row.transpose_2d().unwrap();
    assert_eq!(nz_col.to_ffi_desc().unwrap().storage_dims, vec![2, 1, 16, 16]);

    // Rank < 2 with FractalNz is rejected.
    let v1_buf = create_mock_buffer_for_test(64);
    let v1 = TensorView::contiguous(v1_buf, vec![32], DType::F16)
        .unwrap()
        .with_format(Format::FractalNz);
    assert!(matches!(v1.to_ffi_desc(), Err(CannError::InvalidShape(_))));

    let s0_buf = create_mock_buffer_for_test(4);
    let s0 = TensorView::contiguous(s0_buf, vec![], DType::F32)
        .unwrap()
        .with_format(Format::FractalNz);
    assert!(matches!(s0.to_ffi_desc(), Err(CannError::InvalidShape(_))));

    // Arbitrary non-contiguous strided NZ views are rejected.
    let strided_buf = create_mock_buffer_for_test(16 * 64 * 2);
    let strided_nz =
        TensorView::with_strides(strided_buf, vec![16, 32], vec![64, 1], DType::F16)
            .unwrap()
            .with_format(Format::FractalNz);
    assert!(matches!(
        strided_nz.to_ffi_desc(),
        Err(CannError::InvalidShape(_))
    ));

    // P1-3: 3D batched last-2-axis transposed NZ `[E=4, K=32, N=64]` (physical `[4, 64, 32]`).
    let moe_buf = create_mock_buffer_for_test(4 * 32 * 64 * 2);
    let moe_nz = TensorView::with_strides(
        moe_buf,
        vec![4, 32, 64],
        vec![32 * 64, 1, 32],
        DType::BF16,
    )
    .unwrap()
    .with_format(Format::FractalNz);
    assert_eq!(
        moe_nz.to_ffi_desc().unwrap().storage_dims,
        vec![4, 2, 4, 16, 16]
    );

    // 3D batched last-2-axis transposed NZ with padding `[E=2, K=17, N=33]` -> `[2, 2, 3, 16, 16]`.
    let moe_pad_under = create_mock_buffer_for_test(2 * 17 * 33 * 2);
    let moe_pad_bad = TensorView::with_strides(
        moe_pad_under,
        vec![2, 17, 33],
        vec![17 * 33, 1, 17],
        DType::BF16,
    )
    .unwrap()
    .with_format(Format::FractalNz);
    assert!(matches!(
        moe_pad_bad.to_ffi_desc(),
        Err(CannError::OutOfBounds {
            offset: 0,
            len: 6144,
            capacity: 2244
        })
    ));

    let moe_pad_ok_buf = create_mock_buffer_for_test(6144);
    let moe_pad_ok = TensorView::with_strides(
        moe_pad_ok_buf,
        vec![2, 17, 33],
        vec![17 * 33, 1, 17],
        DType::BF16,
    )
    .unwrap()
    .with_format(Format::FractalNz);
    assert_eq!(
        moe_pad_ok.to_ffi_desc().unwrap().storage_dims,
        vec![2, 2, 3, 16, 16]
    );

    // 3D non-last-2-axes transpose (axes 0 & 1 swapped) is rejected for NZ.
    let bad_3d_buf = create_mock_buffer_for_test(4 * 32 * 64 * 2);
    let bad_3d_nz = TensorView::with_strides(
        bad_3d_buf,
        vec![32, 4, 64],
        vec![64, 32 * 64, 1],
        DType::BF16,
    )
    .unwrap()
    .with_format(Format::FractalNz);
    assert!(matches!(
        bad_3d_nz.to_ffi_desc(),
        Err(CannError::InvalidShape(_))
    ));
}

#[test]
fn trans_matmul_weight_and_nz_format_enforcement() {
    // P0-1: Reject non-ND format passed to trans_matmul_weight.
    let nz_already = TensorView::contiguous(
        create_mock_buffer_for_test(16 * 32 * 2),
        vec![16, 32],
        DType::F16,
    )
    .unwrap()
    .with_format(Format::FractalNz);
    assert!(matches!(
        prepare_trans_matmul_weight_desc(&nz_already),
        Err(CannError::InvalidShape(_))
    ));

    // P0-1: Reject undersized buffer where ND fits (17*32*2=1088) but NZ requires 2048 bytes.
    let under_nd = TensorView::contiguous(
        create_mock_buffer_for_test(17 * 32 * 2),
        vec![17, 32],
        DType::F16,
    )
    .unwrap();
    assert!(matches!(
        prepare_trans_matmul_weight_desc(&under_nd),
        Err(CannError::OutOfBounds {
            offset: 0,
            len: 2048,
            capacity: 1088
        })
    ));

    // P0-1: Full padded buffer passes and sets 1D storage_dims to full buffer element capacity.
    let padded_nd = TensorView::contiguous(
        create_mock_buffer_for_test(4096),
        vec![17, 32],
        DType::F16,
    )
    .unwrap();
    let desc = prepare_trans_matmul_weight_desc(&padded_nd).unwrap();
    assert_eq!(desc.storage_dims, vec![2048]);
    assert_eq!(desc.format_acl, Format::Nd.to_acl());

    // P0-1: Packed I4 buffer capacity in elements = byte_len * 2.
    let i4_nd = TensorView::contiguous(
        create_mock_buffer_for_test(768),
        vec![16, 64],
        DType::I4,
    )
    .unwrap();
    let i4_desc = prepare_trans_matmul_weight_desc(&i4_nd).unwrap();
    assert_eq!(i4_desc.storage_dims, vec![1536]);

    // P0-1: Arbitrary non-contiguous strided view rejected.
    let bad_strided = TensorView::with_strides(
        create_mock_buffer_for_test(16 * 64 * 2),
        vec![16, 32],
        vec![64, 1],
        DType::F16,
    )
    .unwrap();
    assert!(matches!(
        prepare_trans_matmul_weight_desc(&bad_strided),
        Err(CannError::InvalidShape(_))
    ));

    // P1-1: matmul_weight_nz & weight_quant_batch_matmul_nz reject ND weights and accept NZ.
    assert!(matches!(
        require_fractal_nz(&padded_nd, "matmul_weight_nz", "b_nz"),
        Err(CannError::InvalidShape(_))
    ));
    assert!(matches!(
        require_fractal_nz(&padded_nd, "weight_quant_batch_matmul_nz", "weight_nz"),
        Err(CannError::InvalidShape(_))
    ));
    assert!(require_fractal_nz(&nz_already, "matmul_weight_nz", "b_nz").is_ok());
    assert!(require_fractal_nz(&nz_already, "weight_quant_batch_matmul_nz", "weight_nz").is_ok());
}

#[test]
fn mxfp4_dtypes_and_paged_attention_validation() {
    // MXFP4 & E8M0 verified CANN 9.2.1 enum values & byte_len
    assert_eq!(DType::F8E8M0.to_acl(), 37);
    assert_eq!(DType::F4E2M1.to_acl(), 40);

    assert_eq!(DType::F8E8M0.byte_len(0), 0);
    assert_eq!(DType::F8E8M0.byte_len(1), 1);
    assert_eq!(DType::F8E8M0.byte_len(32), 32);
    assert_eq!(DType::F8E8M0.checked_byte_len(128), Some(128));

    assert_eq!(DType::F4E2M1.byte_len(0), 0);
    assert_eq!(DType::F4E2M1.byte_len(1), 1);
    assert_eq!(DType::F4E2M1.byte_len(2), 1);
    assert_eq!(DType::F4E2M1.byte_len(3), 2);
    assert_eq!(DType::F4E2M1.byte_len(128), 64);
    assert_eq!(DType::F4E2M1.byte_len(usize::MAX), usize::MAX / 2 + 1);
    assert_eq!(DType::F4E2M1.checked_byte_len(129), Some(65));

    // DaVinci 32-byte fractal line `c0` for F8E8M0 (c0=32) and F4E2M1 (c0=64)
    let e8m0_nz = TensorView::contiguous(
        create_mock_buffer_for_test(16 * 64),
        vec![16, 64],
        DType::F8E8M0,
    )
    .unwrap()
    .with_format(Format::FractalNz);
    assert_eq!(e8m0_nz.to_ffi_desc().unwrap().storage_dims, vec![2, 1, 16, 32]);

    let fp4_nz = TensorView::contiguous(
        create_mock_buffer_for_test(DType::F4E2M1.byte_len(16 * 128)),
        vec![16, 128],
        DType::F4E2M1,
    )
    .unwrap()
    .with_format(Format::FractalNz);
    assert_eq!(fp4_nz.to_ffi_desc().unwrap().storage_dims, vec![2, 1, 16, 64]);

    let fp4_nd = TensorView::contiguous(
        create_mock_buffer_for_test(1024),
        vec![16, 64],
        DType::F4E2M1,
    )
    .unwrap();
    assert_eq!(
        prepare_trans_matmul_weight_desc(&fp4_nd).unwrap().storage_dims,
        vec![2048]
    );

    // PagedAttention (`incre_flash_attention_v4_paged`) validation
    let valid_bt = TensorView::contiguous(
        create_mock_buffer_for_test(4 * 4),
        vec![1, 4],
        DType::I32,
    )
    .unwrap();
    assert!(validate_incre_flash_attention_v4_paged(&valid_bt, 16, 64, 16, 4).is_ok());
    assert!(validate_incre_flash_attention_v4_paged(&valid_bt, 128, 129, 16, 4).is_ok());

    // block_size <= 0 rejected
    assert!(matches!(
        validate_incre_flash_attention_v4_paged(&valid_bt, 0, 16, 16, 4),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_incre_flash_attention_v4_paged(&valid_bt, -16, 16, 16, 4),
        Err(CannError::InvalidArgument(_))
    ));

    // actual_seq_len <= 0 rejected
    assert!(matches!(
        validate_incre_flash_attention_v4_paged(&valid_bt, 16, 0, 16, 4),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_incre_flash_attention_v4_paged(&valid_bt, 16, -1, 16, 4),
        Err(CannError::InvalidArgument(_))
    ));

    // Non-I32 block_table rejected
    let i64_bt = TensorView::contiguous(
        create_mock_buffer_for_test(4 * 8),
        vec![1, 4],
        DType::I64,
    )
    .unwrap();
    assert!(matches!(
        validate_incre_flash_attention_v4_paged(&i64_bt, 16, 16, 16, 4),
        Err(CannError::InvalidArgument(_))
    ));
    let f32_bt = TensorView::contiguous(
        create_mock_buffer_for_test(4 * 4),
        vec![1, 4],
        DType::F32,
    )
    .unwrap();
    assert!(matches!(
        validate_incre_flash_attention_v4_paged(&f32_bt, 16, 16, 16, 4),
        Err(CannError::InvalidArgument(_))
    ));

    // Invalid block_table shape rejected (must be [1, max_blocks_per_seq])
    let rank1_bt = TensorView::contiguous(
        create_mock_buffer_for_test(4 * 4),
        vec![4],
        DType::I32,
    )
    .unwrap();
    assert!(matches!(
        validate_incre_flash_attention_v4_paged(&rank1_bt, 16, 16, 16, 4),
        Err(CannError::InvalidShape(_))
    ));
    let batch2_bt = TensorView::contiguous(
        create_mock_buffer_for_test(2 * 4 * 4),
        vec![2, 4],
        DType::I32,
    )
    .unwrap();
    assert!(matches!(
        validate_incre_flash_attention_v4_paged(&batch2_bt, 16, 16, 16, 4),
        Err(CannError::InvalidShape(_))
    ));

    // actual_seq_len exceeding max_blocks * block_size rejected
    assert!(matches!(
        validate_incre_flash_attention_v4_paged(&valid_bt, 16, 65, 16, 4),
        Err(CannError::OutOfBounds {
            offset: 0,
            len: 65,
            capacity: 64
        })
    ));
}

#[test]
fn weight_arena_from_misaligned_subslice_enforces_256_alignment() {
    let root = create_mock_buffer_for_test(2048);
    // Start at unaligned offset 13 with capacity 600 (covers absolute bytes 13..613).
    let sub = root.subslice(13, 600).unwrap();
    let mut arena = WeightArena::from_buffer(sub);

    let b0 = arena.alloc(32).unwrap();
    assert_eq!(b0.byte_offset(), 256);
    assert_eq!(b0.byte_offset() % WEIGHT_ALIGN_BYTES, 0);
    assert_eq!(b0.byte_len(), 32);

    let bz = arena.alloc(0).unwrap();
    assert_eq!(bz.byte_offset() % WEIGHT_ALIGN_BYTES, 0);
    assert_eq!(bz.byte_len(), 0);

    // Next allocation aligns absolute offset to 512; 512 + 101 == 613 fits exact end!
    let b1 = arena.alloc(101).unwrap();
    assert_eq!(b1.byte_offset(), 512);
    assert_eq!(b1.byte_offset() % WEIGHT_ALIGN_BYTES, 0);
    assert_eq!(b1.byte_len(), 101);

    // 1 more byte overflows subslice end.
    assert!(matches!(arena.alloc(1), Err(CannError::ArenaOom { .. })));

    // Misaligned subslice too short to reach next 256-byte boundary cannot satisfy even 0-byte align.
    let tiny = root.subslice(13, 100).unwrap();
    let mut tiny_arena = WeightArena::from_buffer(tiny);
    assert!(matches!(tiny_arena.alloc(1), Err(CannError::ArenaOom { .. })));
    assert!(matches!(tiny_arena.alloc(0), Err(CannError::ArenaOom { .. })));
}

#[test]
fn workspace_arena_frozen_and_oom_preserve_invariants() {
    let mut ws = WorkspaceArena::mock_with_limit(512, 1024).unwrap();
    assert_eq!(ws.capacity_bytes(), 512);
    assert_eq!(ws.peak_bytes(), 512);
    assert_eq!(ws.alloc_count(), 1);
    assert!(!ws.is_frozen());

    // Freezing still allows requests within existing capacity.
    ws.set_frozen(true);
    assert!(ws.is_frozen());
    ws.ensure(256).unwrap();
    ws.ensure(512).unwrap();
    assert_eq!(ws.alloc_count(), 1);
    assert_eq!(ws.peak_bytes(), 512);

    // Growth while frozen fails cleanly without mutating peak_bytes or alloc_count.
    let err = ws.ensure(768).unwrap_err();
    assert!(matches!(err, CannError::InvalidArgument(_)));
    assert_eq!(ws.capacity_bytes(), 512);
    assert_eq!(ws.peak_bytes(), 512);
    assert_eq!(ws.alloc_count(), 1);

    // Unfreezing allows growth within limit.
    ws.set_frozen(false);
    ws.ensure(768).unwrap();
    assert_eq!(ws.capacity_bytes(), 768);
    assert_eq!(ws.peak_bytes(), 768);
    assert_eq!(ws.alloc_count(), 2);

    // OOM failure above limit leaves existing buffer, peak_bytes, and alloc_count untouched.
    let oom = ws.ensure(2048).unwrap_err();
    assert!(matches!(oom, CannError::AclStatus { .. }));
    assert_eq!(ws.capacity_bytes(), 768);
    assert_eq!(ws.peak_bytes(), 768);
    assert_eq!(ws.alloc_count(), 2);
}

#[test]
fn runtime_init_errors_cleanly_when_cann_absent() {
    // Negative device_id fails fast before dlopen.
    assert!(matches!(
        CannRuntime::init(-1),
        Err(CannError::InvalidArgument(_))
    ));

    // On hosts without Ascend CANN libraries (e.g. Windows dev machines), init returns
    // CannError::LibraryLoad cleanly AND sets ASCEND_COREDUMP_SIGNAL=none beforehand.
    if cfg!(not(target_os = "linux")) {
        let err = CannRuntime::init(0).unwrap_err();
        assert!(matches!(err, CannError::LibraryLoad { .. }), "unexpected err: {err}");
        assert_eq!(
            std::env::var("ASCEND_COREDUMP_SIGNAL").as_deref(),
            Ok("none")
        );
    }
}

#[test]
fn symbol_report_and_candidate_paths() {
    let report = SymbolReport {
        acl_graph: true,
        has_trans_matmul_weight: true,
        has_matmul_weight_nz: true,
        has_weight_quant_batch_matmul_nz: false,
        has_moe_gating_top_k_softmax_v2: true,
        has_grouped_matmul_v4: true,
        has_swi_glu: true,
        has_grouped_matmul_weight_nz: true,
        has_dynamic_quant: true,
        has_quant_batch_matmul_v3: false,
        has_quant_matmul_v4: true,
        has_add_rms_norm_dynamic_mx_quant: false,
        has_swiglu_mx_quant: true,
        has_grouped_matmul_mx_quant: false,
        ops: vec![
            ("aclnnMm", true),
            ("aclnnChunkGatedDeltaRule", false),
            ("aclnnRmsNorm", true),
            ("aclnnCalculateMatmulWeightSizeV2", true),
            ("aclnnTransMatmulWeight", true),
            ("aclnnMatmulWeightNz", true),
            ("aclnnWeightQuantBatchMatmulNz", false),
            ("aclnnMoeGatingTopKSoftmaxV2", true),
            ("aclnnGroupedMatmulV4", true),
            ("aclnnSwiGlu", true),
            ("aclnnGroupedMatmulWeightNz", true),
        ],
    };
    assert!(report.has_op("aclnnMm"));
    assert!(report.has_op("aclnnCalculateMatmulWeightSizeV2"));
    assert!(report.has_op("aclnnTransMatmulWeight"));
    assert!(report.has_op("aclnnMatmulWeightNz"));
    assert!(!report.has_op("aclnnWeightQuantBatchMatmulNz"));
    assert!(report.has_op("aclnnMoeGatingTopKSoftmaxV2"));
    assert!(report.has_op("aclnnGroupedMatmulV4"));
    assert!(report.has_op("aclnnSwiGlu"));
    assert!(report.has_op("aclnnGroupedMatmulWeightNz"));
    assert!(!report.has_op("aclnnChunkGatedDeltaRule"));
    assert!(!report.has_op("aclnnNonExistent"));
    assert!(report.has_trans_matmul_weight);
    assert!(report.has_matmul_weight_nz);
    assert!(!report.has_weight_quant_batch_matmul_nz);
    assert!(report.has_moe_gating_top_k_softmax_v2);
    assert!(report.has_grouped_matmul_v4);
    assert!(report.has_swi_glu);
    assert!(report.has_grouped_matmul_weight_nz);
    assert_eq!(
        report.missing_ops(),
        vec!["aclnnChunkGatedDeltaRule", "aclnnWeightQuantBatchMatmulNz"]
    );
    // Baseline op counts are unaffected by 950PR optional probes.
    assert_eq!(report.available_count(), 9);
    assert_eq!(report.count_available(), 9);
    assert_eq!(report.total_count(), 11);
    assert_eq!(report.total_ops(), 11);

    let ops_950 = report.probe_950_ops();
    assert_eq!(ops_950.len(), 6);
    assert_eq!(
        ops_950,
        vec![
            ("aclnnDynamicQuant", true),
            ("aclnnQuantBatchMatmulV3", false),
            ("aclnnQuantMatmulV4", true),
            ("aclnnAddRmsNormDynamicMxQuant", false),
            ("aclnnSwigluMxQuant", true),
            ("aclnnGroupedMatmulMxQuant", false),
        ]
    );

    let rendered = report.to_string();
    assert!(rendered.contains("AclGraph=true"));
    assert!(rendered.contains("9/11"));
    assert!(rendered.contains("aclnnChunkGatedDeltaRule"));
    assert!(rendered.contains("aclnnWeightQuantBatchMatmulNz"));
    assert!(rendered.contains("950PR optional quant ops: 3/6"));

    let paths = candidate_library_paths("libopapi.so");
    assert_eq!(paths[0], "libopapi.so");
    assert!(paths
        .iter()
        .any(|p| p.contains("/usr/local/Ascend/cann-9.2.1/aarch64-linux/lib64/libopapi.so")));
    assert!(paths
        .iter()
        .any(|p| p.contains("opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/")));
}

#[test]
fn fp8_e4m3fn_and_hardware_profile_detection() {
    // DType::F8E4M3FN verified ABI, byte_len, NZ c0=32, and trans_matmul_weight capacity
    assert_eq!(DType::F8E4M3FN.to_acl(), 36);
    assert_eq!(DType::F8E4M3FN.byte_len(0), 0);
    assert_eq!(DType::F8E4M3FN.byte_len(1), 1);
    assert_eq!(DType::F8E4M3FN.byte_len(128), 128);
    assert_eq!(DType::F8E4M3FN.checked_byte_len(256), Some(256));

    let fp8_nz = TensorView::contiguous(
        create_mock_buffer_for_test(16 * 64),
        vec![16, 64],
        DType::F8E4M3FN,
    )
    .unwrap()
    .with_format(Format::FractalNz);
    assert_eq!(fp8_nz.to_ffi_desc().unwrap().storage_dims, vec![2, 1, 16, 32]);

    let fp8_nd = TensorView::contiguous(
        create_mock_buffer_for_test(2048),
        vec![16, 64],
        DType::F8E4M3FN,
    )
    .unwrap();
    assert_eq!(
        prepare_trans_matmul_weight_desc(&fp8_nd)
            .unwrap()
            .storage_dims,
        vec![2048]
    );

    // classify_soc_family across known Ascend SoC strings and HBM fallbacks
    const GIB: usize = 1024 * 1024 * 1024;
    assert_eq!(
        classify_soc_family(Some("Ascend910B4"), 32 * GIB),
        SocFamily::Ascend910B
    );
    assert_eq!(
        classify_soc_family(Some("ascend910b2"), 64 * GIB),
        SocFamily::Ascend910B
    );
    assert_eq!(
        classify_soc_family(Some("Ascend950PR"), 128 * GIB),
        SocFamily::Ascend950
    );
    assert_eq!(
        classify_soc_family(Some("Ascend950DT"), 144 * GIB),
        SocFamily::Ascend950
    );
    assert_eq!(
        classify_soc_family(Some("Ascend310P3"), 24 * GIB),
        SocFamily::Ascend310P
    );
    // HBM >= 96 GiB fallback when SoC name is absent or unrecognized
    assert_eq!(classify_soc_family(None, 96 * GIB), SocFamily::Ascend950);
    assert_eq!(classify_soc_family(None, 128 * GIB), SocFamily::Ascend950);
    assert_eq!(
        classify_soc_family(Some("UnknownFutureNpu"), 128 * GIB),
        SocFamily::Ascend950
    );
    assert_eq!(classify_soc_family(None, 32 * GIB), SocFamily::Unknown);
    assert_eq!(classify_soc_family(Some("  "), 64 * GIB), SocFamily::Unknown);

    assert_eq!(SocFamily::Ascend910B.to_string(), "Ascend910B");
    assert_eq!(SocFamily::Ascend950.to_string(), "Ascend950");
    assert_eq!(SocFamily::Ascend310P.to_string(), "Ascend310P");
    assert_eq!(SocFamily::Unknown.to_string(), "Unknown");

    // HardwareProfile on Ascend 910B4 (no 950PR quant ops, FP32 GDN default = false)
    let report_910b = SymbolReport {
        acl_graph: true,
        has_trans_matmul_weight: true,
        has_matmul_weight_nz: true,
        has_weight_quant_batch_matmul_nz: true,
        has_moe_gating_top_k_softmax_v2: true,
        has_grouped_matmul_v4: true,
        has_swi_glu: true,
        has_grouped_matmul_weight_nz: true,
        has_dynamic_quant: false,
        has_quant_batch_matmul_v3: false,
        has_quant_matmul_v4: false,
        has_add_rms_norm_dynamic_mx_quant: false,
        has_swiglu_mx_quant: false,
        has_grouped_matmul_mx_quant: false,
        ops: vec![
            ("aclnnChunkGatedDeltaRule", true),
            ("aclnnRecurrentGatedDeltaRule", true),
        ],
    };
    let p910b = HardwareProfile::from_probe(
        0,
        Some("Ascend910B4".to_string()),
        MemInfo {
            free_bytes: 29 * GIB,
            total_bytes: 32 * GIB,
        },
        &report_910b,
    );
    assert_eq!(p910b.soc_family, SocFamily::Ascend910B);
    assert_eq!(p910b.device_id, 0);
    assert!(p910b.has_acl_graph);
    assert!(p910b.has_fractal_nz);
    assert!(p910b.has_moe_ops);
    assert!(p910b.has_gdn_ops);
    assert!(!p910b.has_fp8_quant_ops);
    assert!(!p910b.has_mxfp4_quant_ops);
    assert!(!p910b.supports_fp32_gdn_default);
    assert!(p910b.to_string().contains("Ascend910B4"));

    // HardwareProfile on Ascend 910B4 must gate FP8 & MXFP4 quant flags to false EVEN WHEN
    // INT8-shared symbols (`aclnnDynamicQuant`, `aclnnQuantBatchMatmulV3`, etc.) are present in libopapi.so.
    let report_with_quant_syms = SymbolReport {
        has_dynamic_quant: true,
        has_quant_batch_matmul_v3: true,
        has_quant_matmul_v4: true,
        has_add_rms_norm_dynamic_mx_quant: true,
        ..report_910b
    };
    let p910b_with_int8_syms = HardwareProfile::from_probe(
        0,
        Some("Ascend910B4".to_string()),
        MemInfo {
            free_bytes: 29 * GIB,
            total_bytes: 32 * GIB,
        },
        &report_with_quant_syms,
    );
    assert_eq!(p910b_with_int8_syms.soc_family, SocFamily::Ascend910B);
    assert!(!p910b_with_int8_syms.has_fp8_quant_ops);
    assert!(!p910b_with_int8_syms.has_mxfp4_quant_ops);
    assert!(!p910b_with_int8_syms.supports_fp32_gdn_default);

    // HardwareProfile on Ascend 950PR with the exact same SymbolReport reports true for FP8 + MXFP4.
    let p950 = HardwareProfile::from_probe(
        1,
        Some("Ascend950PR".to_string()),
        MemInfo {
            free_bytes: 120 * GIB,
            total_bytes: 128 * GIB,
        },
        &report_with_quant_syms,
    );
    assert_eq!(p950.soc_family, SocFamily::Ascend950);
    assert!(p950.has_fp8_quant_ops);
    assert!(p950.has_mxfp4_quant_ops);
    assert!(p950.supports_fp32_gdn_default);
    assert!(p950.to_string().contains("fp32_gdn=true"));
}

#[test]
fn stage1_to_3_operator_argument_validation() {
    // calculate_matmul_weight_size_v2 / trans_matmul_weight shape checks
    assert!(validate_matmul_weight_shape(&[64, 128]).is_ok());
    assert!(validate_matmul_weight_shape(&[8, 64, 128]).is_ok());
    assert!(matches!(
        validate_matmul_weight_shape(&[]),
        Err(CannError::InvalidShape(_))
    ));
    assert!(matches!(
        validate_matmul_weight_shape(&[64]),
        Err(CannError::InvalidShape(_))
    ));
    assert!(matches!(
        validate_matmul_weight_shape(&[0, 128]),
        Err(CannError::InvalidShape(_))
    ));
    assert!(matches!(
        validate_matmul_weight_shape(&[64, -16]),
        Err(CannError::InvalidShape(_))
    ));

    // moe_gating_top_k_softmax_v2 checks
    let logits = TensorView::contiguous(create_mock_buffer_for_test(4 * 8 * 4), vec![4, 8], DType::F32).unwrap();
    let y_out = TensorView::contiguous(create_mock_buffer_for_test(4 * 2 * 4), vec![4, 2], DType::F32).unwrap();
    let idx_out = TensorView::contiguous(create_mock_buffer_for_test(4 * 2 * 4), vec![4, 2], DType::I32).unwrap();
    assert!(validate_moe_gating_args(&logits, 2, &y_out, &idx_out).is_ok());
    assert!(matches!(
        validate_moe_gating_args(&logits, 0, &y_out, &idx_out),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_moe_gating_args(&logits, -1, &y_out, &idx_out),
        Err(CannError::InvalidArgument(_))
    ));

    // grouped_matmul_v4 checks
    let x = vec![
        TensorView::contiguous(create_mock_buffer_for_test(4 * 16 * 2), vec![4, 16], DType::BF16).unwrap(),
    ];
    let w = vec![
        TensorView::contiguous(create_mock_buffer_for_test(2 * 16 * 32 * 2), vec![2, 16, 32], DType::BF16).unwrap(),
    ];
    let out = vec![
        TensorView::contiguous(create_mock_buffer_for_test(4 * 32 * 2), vec![4, 32], DType::BF16).unwrap(),
    ];
    let group_list =
        TensorView::contiguous(create_mock_buffer_for_test(2 * 8), vec![2], DType::I64).unwrap();

    // Valid call with optional empty slices normalized to None
    let descs = validate_grouped_matmul_v4_args(
        &x,
        &w,
        Some(&[]),
        None,
        Some(&[]),
        Some(&group_list),
        &out,
    )
    .unwrap();
    assert_eq!(descs.x.len(), 1);
    assert_eq!(descs.weight.len(), 1);
    assert_eq!(descs.out.len(), 1);
    assert!(descs.bias.is_none());
    assert!(descs.antiquant_offset.is_none());
    assert!(descs.group_list.is_some());

    // Empty required lists rejected
    assert!(matches!(
        validate_grouped_matmul_v4_args(&[], &w, None, None, None, None, &out),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_grouped_matmul_v4_args(&x, &[], None, None, None, None, &out),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_grouped_matmul_v4_args(&x, &w, None, None, None, None, &[]),
        Err(CannError::InvalidArgument(_))
    ));

    // Tampered out-of-bounds view inside optional list rejected
    let mut bad_scale = TensorView::contiguous(create_mock_buffer_for_test(64), vec![32], DType::BF16).unwrap();
    bad_scale.shape = vec![64];
    assert!(matches!(
        validate_grouped_matmul_v4_args(&x, &w, None, Some(&[bad_scale]), None, None, &out),
        Err(CannError::OutOfBounds { .. })
    ));
}

#[test]
fn async_pinned_copy_bounds_validation() {
    // Exact full-buffer and subrange transfers succeed
    assert!(validate_pinned_copy_bounds(0, 1024, 0, 1024, 1024).is_ok());
    assert!(validate_pinned_copy_bounds(256, 1024, 128, 512, 384).is_ok());
    // Zero-length at exact boundary succeeds
    assert!(validate_pinned_copy_bounds(1024, 1024, 512, 512, 0).is_ok());

    // Destination overflow rejected
    assert!(matches!(
        validate_pinned_copy_bounds(512, 1024, 0, 1024, 513),
        Err(CannError::OutOfBounds {
            offset: 512,
            len: 513,
            capacity: 1024
        })
    ));
    // Source overflow rejected
    assert!(matches!(
        validate_pinned_copy_bounds(0, 1024, 256, 512, 257),
        Err(CannError::OutOfBounds {
            offset: 256,
            len: 257,
            capacity: 512
        })
    ));
    // Arithmetic overflow rejected on both sides
    assert!(matches!(
        validate_pinned_copy_bounds(usize::MAX, 1024, 0, 1024, 1),
        Err(CannError::OutOfBounds { .. })
    ));
    assert!(matches!(
        validate_pinned_copy_bounds(0, 1024, usize::MAX, 1024, 1),
        Err(CannError::OutOfBounds { .. })
    ));
}

proptest! {
    #[test]
    fn prop_align_up_256(val in 0usize..1_000_000_000usize) {
        let aligned = align_up(val, WEIGHT_ALIGN_BYTES).unwrap();
        prop_assert!(aligned >= val);
        prop_assert_eq!(aligned % WEIGHT_ALIGN_BYTES, 0);
        prop_assert!(aligned - val < WEIGHT_ALIGN_BYTES);
    }

    #[test]
    fn prop_weight_arena_non_overlapping_aligned(
        sizes in prop::collection::vec(0usize..4096usize, 1..32)
    ) {
        let total_cap: usize = sizes.iter().map(|&s| s + WEIGHT_ALIGN_BYTES).sum::<usize>() + WEIGHT_ALIGN_BYTES;
        let mut arena = WeightArena::from_buffer(create_mock_buffer_for_test(total_cap));
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for &sz in &sizes {
            let buf = arena.alloc(sz).unwrap();
            prop_assert_eq!(buf.byte_offset() % WEIGHT_ALIGN_BYTES, 0);
            prop_assert_eq!(buf.byte_len(), sz);
            if sz > 0 {
                let start = buf.byte_offset();
                let end = start + sz;
                prop_assert!(end <= total_cap);
                for &(prev_s, prev_e) in &ranges {
                    prop_assert!(end <= prev_s || start >= prev_e);
                }
                ranges.push((start, end));
            }
        }
        prop_assert!(arena.used_bytes() <= arena.capacity_bytes());
    }

    #[test]
    fn prop_workspace_arena_no_alloc_after_peak(
        reqs in prop::collection::vec(0usize..65536usize, 1..64)
    ) {
        let mut ws = WorkspaceArena::mock_for_test(0).unwrap();
        let mut max_seen = 0usize;
        for &r in &reqs {
            ws.ensure(r).unwrap();
            max_seen = max_seen.max(r);
            prop_assert_eq!(ws.peak_bytes(), max_seen);
            prop_assert!(ws.capacity_bytes() >= r);
        }
        let allocs_at_peak = ws.alloc_count();
        // Replaying all requests never triggers another allocation!
        for &r in &reqs {
            ws.ensure(r).unwrap();
        }
        prop_assert_eq!(ws.alloc_count(), allocs_at_peak);
    }

    #[test]
    fn prop_subslice_composition(
        cap in 1usize..8192usize,
        off1_frac in 0usize..=100usize,
        len1_frac in 0usize..=100usize,
        off2_frac in 0usize..=100usize,
        len2_frac in 0usize..=100usize,
    ) {
        let root = create_mock_buffer_for_test(cap);
        let off1 = (cap * off1_frac) / 100;
        let len1 = ((cap - off1) * len1_frac) / 100;
        let s1 = root.subslice(off1, len1).unwrap();
        prop_assert_eq!(s1.byte_offset(), off1);
        prop_assert_eq!(s1.byte_len(), len1);

        let off2 = (len1 * off2_frac) / 100;
        let len2 = ((len1 - off2) * len2_frac) / 100;
        let s2 = s1.subslice(off2, len2).unwrap();
        prop_assert_eq!(s2.byte_offset(), off1 + off2);
        prop_assert_eq!(s2.byte_len(), len2);
        prop_assert!(s2.byte_offset() + s2.byte_len() <= cap);
    }

    #[test]
    fn prop_tensor_view_2d_transpose_roundtrip(
        rows in 1i64..64i64,
        cols in 1i64..64i64,
        dtype_idx in 0usize..12usize,
    ) {
        let all_dtypes = [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::I8,
            DType::I32,
            DType::I64,
            DType::U8,
            DType::Bool,
            DType::I4,
            DType::F8E8M0,
            DType::F4E2M1,
            DType::F8E4M3FN,
        ];
        let dtype = all_dtypes[dtype_idx];
        let elems = (rows * cols) as usize;
        let bytes = dtype.byte_len(elems);
        let buf = create_mock_buffer_for_test(bytes);

        let tv = TensorView::contiguous(buf, vec![rows, cols], dtype).unwrap();
        prop_assert_eq!(tv.num_elems(), elems);
        prop_assert!(tv.is_contiguous());

        let tr = tv.transpose_2d().unwrap();
        prop_assert_eq!(tr.shape.as_slice(), &[cols, rows]);
        prop_assert_eq!(tr.strides.as_slice(), &[1, cols]);
        prop_assert_eq!(tr.num_elems(), elems);
        prop_assert!(tr.to_ffi_desc().is_ok());

        let rt = tr.transpose_2d().unwrap();
        prop_assert_eq!(&rt.shape, &tv.shape);
        prop_assert_eq!(&rt.strides, &tv.strides);
        prop_assert!(rt.is_contiguous());

        let flat = tv.reshape(vec![rows * cols]).unwrap();
        prop_assert_eq!(flat.shape, vec![rows * cols]);
        prop_assert_eq!(flat.strides, vec![1]);
    }
}

#[test]
fn device_buffer_is_unique_tracks_clones_and_subslices() {
    let base = create_mock_buffer_for_test(1024);
    assert!(base.is_unique());

    let cloned = base.clone();
    assert!(!base.is_unique());
    assert!(!cloned.is_unique());

    let sub = base.subslice(128, 256).unwrap();
    assert!(!base.is_unique());
    assert!(!sub.is_unique());

    drop(cloned);
    assert!(!base.is_unique());
    assert!(!sub.is_unique());

    drop(sub);
    assert!(base.is_unique());
}

#[test]
fn swi_glu_and_grouped_matmul_weight_nz_argument_validation() {
    // 1. `swi_glu` valid shapes (`dim = -1` and explicit positive `dim = 1`).
    let x_ok = TensorView::contiguous(create_mock_buffer_for_test(4 * 16 * 2), vec![4, 16], DType::BF16).unwrap();
    let out_ok = TensorView::contiguous(create_mock_buffer_for_test(4 * 8 * 2), vec![4, 8], DType::BF16).unwrap();
    assert!(validate_swi_glu_args(&x_ok, -1, &out_ok).is_ok());
    assert!(validate_swi_glu_args(&x_ok, 1, &out_ok).is_ok());

    // Odd split dim rejected.
    let x_odd = TensorView::contiguous(create_mock_buffer_for_test(4 * 15 * 2), vec![4, 15], DType::BF16).unwrap();
    assert!(matches!(
        validate_swi_glu_args(&x_odd, -1, &out_ok),
        Err(CannError::InvalidShape(_))
    ));
    // Mismatched output shape rejected.
    let out_bad = TensorView::contiguous(create_mock_buffer_for_test(4 * 6 * 2), vec![4, 6], DType::BF16).unwrap();
    assert!(matches!(
        validate_swi_glu_args(&x_ok, -1, &out_bad),
        Err(CannError::InvalidShape(_))
    ));
    // Out-of-range dim rejected.
    assert!(matches!(
        validate_swi_glu_args(&x_ok, 2, &out_ok),
        Err(CannError::InvalidArgument(_))
    ));
    // Dtype mismatch rejected.
    let out_f32 = TensorView::contiguous(create_mock_buffer_for_test(4 * 8 * 4), vec![4, 8], DType::F32).unwrap();
    assert!(matches!(
        validate_swi_glu_args(&x_ok, -1, &out_f32),
        Err(CannError::InvalidArgument(_))
    ));

    // 2. `grouped_matmul_weight_nz` requires `Format::FractalNz` weights & equal list lengths.
    let xs = vec![
        TensorView::contiguous(create_mock_buffer_for_test(2 * 16 * 2), vec![2, 16], DType::BF16).unwrap(),
        TensorView::contiguous(create_mock_buffer_for_test(3 * 16 * 2), vec![3, 16], DType::BF16).unwrap(),
    ];
    let ws_nz = vec![
        TensorView::contiguous(create_mock_buffer_for_test(16 * 32 * 2), vec![16, 32], DType::BF16)
            .unwrap()
            .with_format(Format::FractalNz),
        TensorView::contiguous(create_mock_buffer_for_test(16 * 32 * 2), vec![16, 32], DType::BF16)
            .unwrap()
            .with_format(Format::FractalNz),
    ];
    let outs = vec![
        TensorView::contiguous(create_mock_buffer_for_test(2 * 32 * 2), vec![2, 32], DType::BF16).unwrap(),
        TensorView::contiguous(create_mock_buffer_for_test(3 * 32 * 2), vec![3, 32], DType::BF16).unwrap(),
    ];
    let descs = validate_grouped_matmul_weight_nz_args(&xs, &ws_nz, None, None, None, None, &outs).unwrap();
    assert_eq!(descs.x.len(), 2);
    assert_eq!(descs.weight.len(), 2);
    assert_eq!(descs.out.len(), 2);

    // Non-NZ weight rejected.
    let ws_nd = vec![
        TensorView::contiguous(create_mock_buffer_for_test(16 * 32 * 2), vec![16, 32], DType::BF16).unwrap(),
        ws_nz[1].clone(),
    ];
    assert!(matches!(
        validate_grouped_matmul_weight_nz_args(&xs, &ws_nd, None, None, None, None, &outs),
        Err(CannError::InvalidShape(_))
    ));

    // Empty or mismatched list lengths rejected.
    assert!(matches!(
        validate_grouped_matmul_weight_nz_args(&[], &[], None, None, None, None, &[]),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_grouped_matmul_weight_nz_args(&xs[..1], &ws_nz, None, None, None, None, &outs),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_grouped_matmul_weight_nz_args(&xs, &ws_nz, None, None, None, None, &outs[..1]),
        Err(CannError::InvalidArgument(_))
    ));
    let scale_one = vec![TensorView::contiguous(create_mock_buffer_for_test(32 * 2), vec![32], DType::BF16).unwrap()];
    assert!(matches!(
        validate_grouped_matmul_weight_nz_args(&xs, &ws_nz, None, Some(&scale_one), None, None, &outs),
        Err(CannError::InvalidArgument(_))
    ));
}

#[test]
fn scalar_dtype_and_from_impls() {
    assert_eq!(Scalar::from(1.5f32).dtype(), DType::F32);
    assert_eq!(Scalar::from(2.5f64).dtype(), DType::F64);
    assert_eq!(Scalar::F16Bits(0x3c00).dtype(), DType::F16);
    assert_eq!(Scalar::BF16Bits(0x3f80).dtype(), DType::BF16);
    assert_eq!(Scalar::from(-3i8).dtype(), DType::I8);
    assert_eq!(Scalar::from(-16i16).dtype(), DType::I16);
    assert_eq!(Scalar::from(-32i32).dtype(), DType::I32);
    assert_eq!(Scalar::from(-64i64).dtype(), DType::I64);
    assert_eq!(Scalar::from(7u8).dtype(), DType::U8);
    assert_eq!(Scalar::from(9u32).dtype(), DType::U32);
    assert_eq!(Scalar::from(true).dtype(), DType::Bool);

    // Confirm NZ and byte capacity handle I16, U32, and F64 cleanly.
    let buf_f64 = create_mock_buffer_for_test(16 * 8 * 8);
    let tv_f64 = TensorView::contiguous(buf_f64, vec![16, 8], DType::F64)
        .unwrap()
        .with_format(Format::FractalNz);
    assert_eq!(tv_f64.to_ffi_desc().unwrap().storage_dims, vec![2, 1, 16, 4]);

    let buf_u32 = create_mock_buffer_for_test(16 * 8 * 4);
    let tv_u32 = TensorView::contiguous(buf_u32, vec![16, 8], DType::U32)
        .unwrap()
        .with_format(Format::FractalNz);
    assert_eq!(tv_u32.to_ffi_desc().unwrap().storage_dims, vec![1, 1, 16, 8]);

    let buf_i16 = create_mock_buffer_for_test(16 * 16 * 2);
    let tv_i16 = TensorView::contiguous(buf_i16, vec![16, 16], DType::I16)
        .unwrap()
        .with_format(Format::FractalNz);
    assert_eq!(tv_i16.to_ffi_desc().unwrap().storage_dims, vec![1, 1, 16, 16]);
}

#[test]
fn auto_discovery_roots_paths_and_env_inference() {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_base = std::env::temp_dir().join(format!("velta_cann_discovery_test_{nonce}"));
    let env_dir = tmp_base.join("custom_env_root");
    let v_850 = tmp_base.join("cann-8.5.0");
    let v_921 = tmp_base.join("cann-9.2.1");
    let v_910 = tmp_base.join("cann-9.10.0");
    let latest_tk = tmp_base.join("ascend-toolkit").join("latest");
    let tk_930 = tmp_base.join("ascend-toolkit").join("9.3.0");
    let lib_dir = v_921.join("aarch64-linux").join("lib64");
    let opp_aicpu = v_921.join("opp").join("built-in").join("op_impl").join("aicpu");

    for dir in [&env_dir, &v_850, &v_910, &latest_tk, &tk_930, &lib_dir, &opp_aicpu] {
        fs::create_dir_all(dir).unwrap();
    }

    let env_roots = vec![env_dir.to_string_lossy().into_owned(), v_921.to_string_lossy().into_owned()];
    let roots = discover_cann_roots_with(&env_roots, &[tmp_base.as_path()]);

    // Priority: explicit env roots first -> latest symlinks/dirs -> descending numeric versions -> dedup.
    assert_eq!(roots[0], env_dir);
    assert_eq!(roots[1], v_921);
    assert_eq!(roots[2], latest_tk);
    assert_eq!(roots[3], v_910);
    assert_eq!(roots[4], tk_930);
    assert_eq!(roots[5], v_850);
    assert_eq!(
        roots.iter().filter(|p| **p == v_921).count(),
        1,
        "duplicate roots must be removed"
    );

    // Candidate paths always start with bare soname, exclude stub/, and include opp path for libopapi.so.
    let sample_roots = vec![PathBuf::from("/opt/ascend/cann-9.2.1")];
    let opapi_paths = candidate_library_paths_with("libopapi.so", "aarch64-linux", "aarch64", &sample_roots);
    assert_eq!(opapi_paths[0], "libopapi.so");
    assert!(opapi_paths.iter().all(|p| !p.contains("/stub/")));
    assert!(opapi_paths
        .iter()
        .any(|p| p == "/opt/ascend/cann-9.2.1/aarch64-linux/lib64/libopapi.so"));
    assert!(opapi_paths
        .iter()
        .any(|p| p == "/opt/ascend/cann-9.2.1/runtime/lib64/libopapi.so"));
    assert!(opapi_paths.iter().any(|p| {
        p == "/opt/ascend/cann-9.2.1/opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/aarch64/libopapi.so"
    }));

    // infer_cann_env finds root, opp_path, and aicpu_path from a loaded library path.
    let fake_so = lib_dir.join("libopapi.so");
    let fake_so_str = fake_so.to_string_lossy().into_owned();
    let inferred = infer_cann_env(&[fake_so_str.as_str()], &[]).unwrap();
    assert_eq!(inferred.cann_root, v_921);
    assert_eq!(inferred.opp_path, Some(v_921.join("opp")));
    assert_eq!(inferred.aicpu_path, Some(v_921.clone()));

    // Clean bare soname falls back to discovered roots.
    let inferred_fallback = infer_cann_env(&["libopapi.so"], std::slice::from_ref(&v_921)).unwrap();
    assert_eq!(inferred_fallback.cann_root, v_921);

    // LoadedLibraries Display formats all fields cleanly.
    let ll = LoadedLibraries {
        ascendcl: "/a/libascendcl.so".into(),
        nnopbase: "/a/libnnopbase.so".into(),
        opapi: "/a/libopapi.so".into(),
        cann_root: Some("/a".into()),
    };
    let disp = ll.to_string();
    assert!(disp.contains("root=/a") && disp.contains("opapi=/a/libopapi.so"));

    let _ = fs::remove_dir_all(&tmp_base);
}

#[test]
fn tier1_2d_copy_and_conv_pool_upsample_validation() {
    // 2D copy bounds
    assert!(validate_2d_copy_bounds(0, 0, 0, 0, 0, 4).is_ok());
    assert!(validate_2d_copy_bounds(0, 0, 0, 0, 16, 0).is_ok());
    assert!(validate_2d_copy_bounds(2 * 32 + 16, 32, 2 * 24 + 16, 24, 16, 3).is_ok());
    assert!(matches!(
        validate_2d_copy_bounds(128, 12, 128, 24, 16, 2),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_2d_copy_bounds(128, 24, 128, 12, 16, 2),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_2d_copy_bounds(79, 32, 128, 24, 16, 3),
        Err(CannError::OutOfBounds { .. })
    ));
    assert!(matches!(
        validate_2d_copy_bounds(128, usize::MAX, 128, 24, 16, 3),
        Err(CannError::OutOfBounds { .. })
    ));

    // Convolution validation
    let x1d = TensorView::contiguous(create_mock_buffer_for_test(5 * 4), vec![1, 1, 5], DType::F32).unwrap();
    let w1d = TensorView::contiguous(create_mock_buffer_for_test(3 * 4), vec![1, 1, 3], DType::F32).unwrap();
    assert!(validate_convolution_args(&x1d, &w1d, &[1], &[0], &[1], &[0], 1).is_ok());
    assert!(matches!(
        validate_convolution_args(&x1d, &w1d, &[1, 1], &[0], &[1], &[0], 1),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_convolution_args(&x1d, &w1d, &[0], &[0], &[1], &[0], 1),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_convolution_args(&x1d, &w1d, &[1], &[-1], &[1], &[0], 1),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_convolution_args(&x1d, &w1d, &[1], &[0], &[1], &[0], 0),
        Err(CannError::InvalidArgument(_))
    ));

    // AvgPool2d & Upsample validation
    let x2d = TensorView::contiguous(create_mock_buffer_for_test(16 * 4), vec![1, 1, 4, 4], DType::F32).unwrap();
    assert!(validate_avg_pool2d_args(&x2d, &[2, 2], &[2, 2], &[0, 0]).is_ok());
    assert!(validate_avg_pool2d_args(&x2d, &[2, 2], &[], &[0, 0]).is_ok());
    let pool_out =
        TensorView::contiguous(create_mock_buffer_for_test(4 * 4), vec![1, 1, 2, 2], DType::F32)
            .unwrap();
    let pool_idx =
        TensorView::contiguous(create_mock_buffer_for_test(4 * 4), vec![1, 1, 2, 2], DType::I32)
            .unwrap();
    let pool_idx_bad_dtype =
        TensorView::contiguous(create_mock_buffer_for_test(4 * 8), vec![1, 1, 2, 2], DType::I64)
            .unwrap();
    assert!(validate_max_pool2d_args(&x2d, &pool_out, &pool_idx, &[2, 2], &[2, 2], &[0, 0], &[1, 1]).is_ok());
    assert!(validate_max_pool2d_args(&x2d, &pool_out, &pool_idx, &[2, 2], &[], &[0, 0], &[1, 1]).is_ok());
    assert!(matches!(
        validate_max_pool2d_args(&x2d, &pool_out, &pool_idx_bad_dtype, &[2, 2], &[2, 2], &[0, 0], &[1, 1]),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_max_pool2d_args(&x1d, &pool_out, &pool_idx, &[2, 2], &[2, 2], &[0, 0], &[1, 1]),
        Err(CannError::InvalidShape(_))
    ));
    assert!(matches!(
        validate_avg_pool2d_args(&x1d, &[2], &[1], &[0]),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_avg_pool2d_args(&x2d, &[0, 2], &[2, 2], &[0, 0]),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(validate_upsample_args(&x1d, 3, &[8], 1, "upsample_nearest_1d").is_ok());
    assert!(validate_upsample_args(&x2d, 4, &[8, 8], 2, "upsample_nearest_2d").is_ok());
    assert!(matches!(
        validate_upsample_args(&x2d, 4, &[0, 8], 2, "upsample_bilinear_2d"),
        Err(CannError::InvalidArgument(_))
    ));
    assert!(matches!(
        validate_upsample_args(&x1d, 4, &[8, 8], 2, "upsample_nearest_2d"),
        Err(CannError::InvalidShape(_))
    ));
}

#[test]
fn elf64_dt_needed_parser_extracts_sonames() {
    use std::io::Cursor;

    // Layout:
    //   0x000..0x040: ELF64 LE header (e_phoff=64, e_phentsize=56, e_phnum=2)
    //   0x040..0x078: PT_LOAD (p_offset=0x100, p_vaddr=0x1000, p_filesz=0x100)
    //   0x078..0x0B0: PT_DYNAMIC (p_offset=0x100, p_vaddr=0x1000, p_filesz=0x50)
    //   0x100..0x150: 5 x Elf64_Dyn (16 bytes each)
    //   0x160..0x190: strtab ("\0libascend_hal.so\0libc_sec.so\0")
    let mut buf = vec![0u8; 0x200];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    buf[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum

    // PT_LOAD covering [0x1000, 0x1100) -> file [0x100, 0x200)
    let ph0 = 0x40;
    buf[ph0..ph0 + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    buf[ph0 + 8..ph0 + 16].copy_from_slice(&0x100u64.to_le_bytes()); // p_offset
    buf[ph0 + 16..ph0 + 24].copy_from_slice(&0x1000u64.to_le_bytes()); // p_vaddr
    buf[ph0 + 32..ph0 + 40].copy_from_slice(&0x100u64.to_le_bytes()); // p_filesz

    // PT_DYNAMIC at 0x100 (5 entries = 80 bytes)
    let ph1 = 0x78;
    buf[ph1..ph1 + 4].copy_from_slice(&2u32.to_le_bytes()); // PT_DYNAMIC
    buf[ph1 + 8..ph1 + 16].copy_from_slice(&0x100u64.to_le_bytes()); // p_offset
    buf[ph1 + 16..ph1 + 24].copy_from_slice(&0x1000u64.to_le_bytes()); // p_vaddr
    buf[ph1 + 32..ph1 + 40].copy_from_slice(&0x50u64.to_le_bytes()); // p_filesz

    let strtab_bytes = b"\0libascend_hal.so\0libc_sec.so\0";
    buf[0x160..0x160 + strtab_bytes.len()].copy_from_slice(strtab_bytes);
    let lib1_off = 1u64;
    let lib2_off = (1 + "libascend_hal.so".len() + 1) as u64;

    let write_dyn = |b: &mut [u8], idx: usize, tag: i64, val: u64| {
        let base = 0x100 + idx * 16;
        b[base..base + 8].copy_from_slice(&tag.to_le_bytes());
        b[base + 8..base + 16].copy_from_slice(&val.to_le_bytes());
    };
    write_dyn(&mut buf, 0, 1, lib1_off); // DT_NEEDED
    write_dyn(&mut buf, 1, 1, lib2_off); // DT_NEEDED
    write_dyn(&mut buf, 2, 5, 0x1060); // DT_STRTAB (vaddr matching file 0x160)
    write_dyn(&mut buf, 3, 10, strtab_bytes.len() as u64); // DT_STRSZ
    write_dyn(&mut buf, 4, 0, 0); // DT_NULL

    let mut cur = Cursor::new(buf);
    let parsed = crate::ffi::loader::parse_elf64_dt_needed_from_reader(&mut cur);
    assert_eq!(parsed, vec!["libascend_hal.so", "libc_sec.so"]);

    let mut bad = Cursor::new(b"not an elf file".to_vec());
    assert!(crate::ffi::loader::parse_elf64_dt_needed_from_reader(&mut bad).is_empty());
}

#[test]
fn acl_status_error_formats_optional_detail() {
    let plain = CannError::AclStatus {
        api: "aclnnConvolutionGetWorkspaceSize",
        code: 161002,
        detail: None,
    };
    assert_eq!(
        plain.to_string(),
        "CANN API 'aclnnConvolutionGetWorkspaceSize' failed with status code 161002"
    );

    let detailed = CannError::AclStatus {
        api: "aclnnConvolutionGetWorkspaceSize",
        code: 161002,
        detail: Some("expected format NCHW".to_string()),
    };
    assert_eq!(
        detailed.to_string(),
        "CANN API 'aclnnConvolutionGetWorkspaceSize' failed with status code 161002: expected format NCHW"
    );
}
