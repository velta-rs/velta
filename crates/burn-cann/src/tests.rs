//! Offline unit tests runnable without Ascend CANN libraries or NPU hardware.

use std::sync::Arc;

use burn_backend::{
    BoolStore, DType, DTypeUsage, Device, DeviceOps, FloatDType, IntDType, Shape, Slice,
    TensorMetadata,
};
use velta_cann::{CannRuntime, DeviceBuffer, Format};

use crate::device::{
    cann_dtype_usage, CannDevice, RngState, CANN_DEVICE_TYPE_ID, DEFAULT_WORKSPACE_BYTES,
};
use crate::tensor::{
    broadcast_shape, burn_to_cann_dtype, contiguous_strides, dtype_byte_len,
    is_contiguous_strides, plan_positive_slice, scalar_to_cann, CannQTensor, CannTensor,
};
use burn_backend::quantization::QuantScheme;
use burn_backend::Scalar;
use velta_cann::{DType as CannDType, Scalar as CannScalar};

#[test]
fn device_id_avoids_reserved_router_range() {
    assert!(!(252..=255).contains(&CANN_DEVICE_TYPE_ID));
    assert_ne!(CANN_DEVICE_TYPE_ID, 0);
    let dev = CannDevice::new(3);
    let id = dev.to_id();
    assert_eq!(id.type_id, CANN_DEVICE_TYPE_ID);
    assert_eq!(id.index_id, 3);
    assert_eq!(CannDevice::from_id(id), dev);
}

#[test]
fn device_defaults_match_design_contract() {
    let settings = CannDevice::default().defaults();
    assert_eq!(settings.float_dtype, FloatDType::F32);
    assert_eq!(settings.int_dtype, IntDType::I32);
    assert_eq!(DType::from(settings.bool_dtype), DType::Bool(BoolStore::Native));
    assert_eq!(DEFAULT_WORKSPACE_BYTES, 16 * 1024 * 1024);
}

#[test]
fn dtype_usage_matches_supported_boundaries() {
    let accel = DTypeUsage::Storage | DTypeUsage::Arithmetic | DTypeUsage::Accelerated;
    assert_eq!(cann_dtype_usage(DType::F32), accel);
    assert_eq!(cann_dtype_usage(DType::F16), accel);
    assert_eq!(cann_dtype_usage(DType::BF16), accel);
    assert_eq!(
        cann_dtype_usage(DType::F64),
        burn_backend::DTypeUsageSet::from(DTypeUsage::Storage)
    );
    assert_eq!(cann_dtype_usage(DType::I32), DTypeUsage::general());
    assert_eq!(cann_dtype_usage(DType::I64), DTypeUsage::general());
    assert_eq!(cann_dtype_usage(DType::U8), DTypeUsage::general());
    assert_eq!(cann_dtype_usage(DType::U32), DTypeUsage::general());
    assert_eq!(
        cann_dtype_usage(DType::Bool(BoolStore::Native)),
        DTypeUsage::general()
    );
    assert_eq!(
        cann_dtype_usage(DType::Bool(BoolStore::U8)),
        DTypeUsage::general()
    );
    assert!(cann_dtype_usage(DType::Flex32).is_empty());
    assert!(cann_dtype_usage(DType::U16).is_empty());
    assert!(cann_dtype_usage(DType::U64).is_empty());
    assert!(cann_dtype_usage(DType::Bool(BoolStore::U32)).is_empty());
    assert!(cann_dtype_usage(DType::QFloat(QuantScheme::default())).is_empty());
}

#[test]
fn burn_to_cann_dtype_mapping() {
    assert_eq!(burn_to_cann_dtype(DType::F32).unwrap(), CannDType::F32);
    assert_eq!(burn_to_cann_dtype(DType::F16).unwrap(), CannDType::F16);
    assert_eq!(burn_to_cann_dtype(DType::BF16).unwrap(), CannDType::BF16);
    assert_eq!(burn_to_cann_dtype(DType::F64).unwrap(), CannDType::F64);
    assert_eq!(burn_to_cann_dtype(DType::I8).unwrap(), CannDType::I8);
    assert_eq!(burn_to_cann_dtype(DType::I16).unwrap(), CannDType::I16);
    assert_eq!(burn_to_cann_dtype(DType::I32).unwrap(), CannDType::I32);
    assert_eq!(burn_to_cann_dtype(DType::I64).unwrap(), CannDType::I64);
    assert_eq!(burn_to_cann_dtype(DType::U8).unwrap(), CannDType::U8);
    assert_eq!(burn_to_cann_dtype(DType::U32).unwrap(), CannDType::U32);
    assert_eq!(
        burn_to_cann_dtype(DType::Bool(BoolStore::Native)).unwrap(),
        CannDType::Bool
    );
    assert!(burn_to_cann_dtype(DType::U16).is_err());
    assert!(burn_to_cann_dtype(DType::U64).is_err());
    assert!(burn_to_cann_dtype(DType::Flex32).is_err());
    assert!(burn_to_cann_dtype(DType::Bool(BoolStore::U32)).is_err());
}

#[test]
fn scalar_conversion_preserves_types() {
    assert_eq!(
        scalar_to_cann(Scalar::Float(2.5), DType::F32).unwrap(),
        CannScalar::F32(2.5)
    );
    assert_eq!(
        scalar_to_cann(Scalar::Float(2.5), DType::F64).unwrap(),
        CannScalar::F64(2.5)
    );
    assert_eq!(
        scalar_to_cann(Scalar::Int(-7), DType::I32).unwrap(),
        CannScalar::I32(-7)
    );
    assert_eq!(
        scalar_to_cann(Scalar::Int(9), DType::I64).unwrap(),
        CannScalar::I64(9)
    );
    assert_eq!(
        scalar_to_cann(Scalar::Bool(true), DType::Bool(BoolStore::Native)).unwrap(),
        CannScalar::Bool(true)
    );
}

#[test]
fn contiguous_strides_and_broadcast_geometry() {
    let shape = Shape::from([2, 3, 4]);
    let strides = contiguous_strides(&shape);
    assert_eq!(strides, vec![12, 4, 1]);
    assert!(is_contiguous_strides(&shape, &strides));
    assert!(!is_contiguous_strides(&shape, &[4, 12, 1]));
    assert!(is_contiguous_strides(&Shape::from([0, 5]), &[5, 1]));
    assert!(is_contiguous_strides(&Shape::from([2, 1, 4]), &[4, 99, 1]));

    assert_eq!(
        broadcast_shape(&Shape::from([2, 1, 4]), &Shape::from([3, 4])).unwrap(),
        Shape::from([2, 3, 4])
    );
    assert!(broadcast_shape(&Shape::from([2, 3]), &Shape::from([2, 4])).is_err());
    assert_eq!(dtype_byte_len(DType::F32, 0).unwrap(), 0);
    assert_eq!(dtype_byte_len(DType::F32, 6).unwrap(), 24);
}

#[test]
fn positive_slice_planning_and_negative_step_detection() {
    let shape = Shape::from([4, 6]);
    let strides = contiguous_strides(&shape);
    let (off, out_shape, out_strides) =
        plan_positive_slice(&shape, &strides, &[Slice::new(1, Some(4), 1), Slice::new(2, Some(6), 2)], 4)
            .unwrap();
    assert_eq!(off, (6 + 2) * 4);
    assert_eq!(out_shape, Shape::from([3, 2]));
    assert_eq!(out_strides, vec![6, 2]);

    assert!(plan_positive_slice(&shape, &strides, &[Slice::new(0, None, -1)], 4).is_none());
}

#[test]
fn rng_state_is_deterministic_and_advances_offsets() {
    let mut a = RngState::new(42);
    let mut b = RngState::new(42);
    assert_eq!(a.next_uniform_args(16), (42, 0));
    assert_eq!(a.next_normal_args(8), (42, 16));
    assert_eq!(a.next_uniform_args(1), (42, 24));
    assert_eq!(b.next_uniform_args(16), (42, 0));
    assert_eq!(b.next_normal_args(8), (42, 16));
    assert_eq!(a.next_u64(), b.next_u64());
    assert!((0.0..1.0).contains(&a.next_f64()));
}

#[test]
fn mock_buffer_tensor_view_and_metadata_without_npu() {
    let buf = DeviceBuffer::mock_for_test(24);
    assert!(buf.is_unique());
    let cloned = buf.clone();
    assert!(!buf.is_unique());
    drop(cloned);
    assert!(buf.is_unique());

    // Validate CannTensor / CannQTensor metadata helper logic via runtime-optional checks.
    assert_eq!(Format::Nd.to_acl(), 2);
    let _: fn(CannTensor) -> Shape = |t| t.shape();
    let _: fn(CannQTensor) -> bool = |q| q.can_mut();
    let _: fn(i32) -> velta_cann::CannResult<Arc<CannRuntime>> = |id| CannRuntime::init(id).map(Arc::new);
}
