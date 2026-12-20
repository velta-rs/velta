use thiserror::Error;

/// Unified error type for `velta-infer`.
#[derive(Debug, Error)]
pub enum InferError {
    #[error("CANN runtime error: {0}")]
    Cann(#[from] velta_cann::CannError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("shape or dimension error: {0}")]
    Shape(String),

    #[error("dtype error: {0}")]
    DType(String),

    #[error("weight error: {0}")]
    Weight(String),

    #[error("model config error: {0}")]
    Config(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("runtime execution error: {0}")]
    Runtime(String),

    #[error("verification failed: {0}")]
    Verify(String),

    #[error("unsupported operation: {0}")]
    Unsupported(String),
}

pub type InferResult<T> = Result<T, InferError>;
