use thiserror::Error;

/// Error type for all Huawei Ascend CANN runtime, allocator, ACLNN, and AclGraph operations.
#[derive(Debug, Error)]
pub enum CannError {
    /// Failed to dynamically load a required CANN shared library via `dlopen`.
    #[error("failed to load CANN shared library '{lib}': {message}")]
    LibraryLoad { lib: String, message: String },

    /// A required or optional CANN C symbol was not found in the loaded shared library.
    #[error("missing CANN symbol '{symbol}' in '{lib}'")]
    MissingSymbol {
        lib: &'static str,
        symbol: &'static str,
    },

    /// A CANN runtime, meta, ACLNN, or AclGraph C API call returned a non-zero status code.
    #[error("CANN API '{api}' failed with status code {code}{}", format_acl_detail(detail))]
    AclStatus {
        api: &'static str,
        code: i32,
        detail: Option<String>,
    },

    /// A CANN handle constructor returned a null pointer unexpectedly.
    #[error("CANN API '{api}' returned null handle")]
    NullHandle { api: &'static str },

    /// Requested byte range exceeds buffer capacity or overflows `usize`.
    #[error("buffer out of bounds: offset {offset} + len {len} exceeds capacity {capacity}")]
    OutOfBounds {
        offset: usize,
        len: usize,
        capacity: usize,
    },

    /// Fixed-capacity `WeightArena` does not have enough space for the requested allocation.
    #[error("weight arena out of memory: requested {requested} bytes, remaining {remaining} of {capacity} bytes")]
    ArenaOom {
        requested: usize,
        remaining: usize,
        capacity: usize,
    },

    /// Invalid tensor dimensions, strides, contiguity, or layout.
    #[error("invalid tensor shape or strides: {0}")]
    InvalidShape(String),

    /// Invalid caller-supplied argument (e.g. interior NUL byte in layout string or overflow).
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// A host-only mock buffer was passed into a real CANN FFI operation.
    #[error("cannot use host mock buffer in real CANN FFI call '{api}'")]
    MockBufferUnsupported { api: &'static str },
}

/// Result alias for `velta-cann` operations.
pub type CannResult<T> = Result<T, CannError>;

fn format_acl_detail(detail: &Option<String>) -> String {
    match detail {
        Some(msg) if !msg.is_empty() => format!(": {msg}"),
        _ => String::new(),
    }
}
