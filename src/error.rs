use axum::{
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};

/// Everything that can go wrong with an embedding request, and the HTTP status each one maps to.
#[derive(Debug, Clone, thiserror::Error)]
pub enum EmbedError {
    /// The requested model is not the one this server serves.
    #[error("{0}")]
    NotFound(String),
    /// The request itself is wrong (bad field, unsupported dimension, too many inputs...).
    #[error("{0}")]
    BadRequest(String),
    /// A text is longer than the model's context and truncation was not allowed.
    #[error("{0}")]
    TooLong(String),
    /// The model failed while computing.
    #[error("embedding failed: {0}")]
    Backend(String),
    /// The server cannot serve right now (failed, shutting down).
    #[error("unavailable: {0}")]
    Unavailable(String),
    /// Too much work is queued; try again shortly.
    #[error("overloaded: {0}")]
    Overloaded(String),
    /// The request took longer than the server allows.
    #[error("timed out after {0} s")]
    Timeout(u64),
    /// Missing or wrong API key.
    #[error("invalid or missing API key")]
    Unauthorized,
}

impl EmbedError {
    pub fn status(&self) -> StatusCode {
        match self {
            EmbedError::NotFound(_) => StatusCode::NOT_FOUND,
            EmbedError::BadRequest(_) => StatusCode::BAD_REQUEST,
            EmbedError::TooLong(_) => StatusCode::PAYLOAD_TOO_LARGE,
            EmbedError::Backend(_) => StatusCode::INTERNAL_SERVER_ERROR,
            EmbedError::Unavailable(_) | EmbedError::Overloaded(_) => StatusCode::SERVICE_UNAVAILABLE,
            EmbedError::Timeout(_) => StatusCode::GATEWAY_TIMEOUT,
            EmbedError::Unauthorized => StatusCode::UNAUTHORIZED,
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            EmbedError::NotFound(_) => "model_not_found",
            EmbedError::BadRequest(_) => "invalid_request",
            EmbedError::TooLong(_) => "input_too_long",
            EmbedError::Backend(_) => "backend_error",
            EmbedError::Unavailable(_) => "unavailable",
            EmbedError::Overloaded(_) => "overloaded",
            EmbedError::Timeout(_) => "timeout",
            EmbedError::Unauthorized => "unauthorized",
        }
    }
}

impl IntoResponse for EmbedError {
    fn into_response(self) -> Response {
        let body = Json(serde_json::json!({"error": {"message": self.to_string(), "type": self.kind()}}));
        let mut resp = (self.status(), body).into_response();
        if matches!(self, EmbedError::Overloaded(_)) {
            resp.headers_mut().insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
        }
        resp
    }
}
