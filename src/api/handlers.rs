use crate::models::model_trait::ClassificationResult;
use crate::services::classification::ClassificationService;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::RwLock;
use warp::Rejection;
use warp::reply::Json;

/// Запрос на анализ
#[derive(Debug, Deserialize)]
pub struct AnalyzeRequest {
    pub texts: Vec<String>,
    #[serde(default)]
    pub use_cache: bool,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
}

fn default_batch_size() -> usize {
    32
}

/// Ответ API
#[derive(Debug, Serialize)]
pub struct ApiResponse<T: Serialize> {
    pub success: bool,
    pub data: T,
    pub processing_time_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Ответ для анализа
#[derive(Debug, Serialize)]
pub struct AnalyzeResponse {
    pub results: Vec<ClassificationResult>,
    pub total_texts: usize,
    pub avg_confidence: f64,
}

/// Health check ответ
#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
    pub models_loaded: usize,
    pub cache_size: usize,
    pub uptime_seconds: u64,
    pub total_requests: u64,
    pub cache_hit_rate: f64,
}

/// Обработчик анализа
pub async fn analyze_handler(
    request: AnalyzeRequest,
    service: Arc<RwLock<ClassificationService>>,
) -> Result<Json, Rejection> {
    let start = Instant::now();

    let service = service.read().await;

    let results = service.classify_batch(request.texts).await.map_err(|e| {
        tracing::error!("Ошибка анализа: {}", e);
        warp::reject::reject()
    })?;

    let total_texts = results.len();
    let avg_confidence = if results.is_empty() {
        0.0
    } else {
        results.iter().map(|r| r.confidence).sum::<f64>() / results.len() as f64
    };

    let processing_time = start.elapsed().as_millis() as u64;

    let response = ApiResponse {
        success: true,
        data: AnalyzeResponse {
            results,
            total_texts,
            avg_confidence,
        },
        processing_time_ms: processing_time,
        error: None,
    };

    Ok(warp::reply::json(&response))
}

/// Health check обработчик
pub async fn health_handler(
    service: Arc<RwLock<ClassificationService>>,
) -> Result<Json, Rejection> {
    let service = service.read().await;
    let stats = service.get_stats().await;

    let now = std::time::SystemTime::now();
    let uptime = now
        .duration_since(stats.started_at)
        .unwrap_or_default()
        .as_secs();

    let cache_hit_rate = if stats.total_requests == 0 {
        0.0
    } else {
        stats.cache_hits as f64 / stats.total_requests as f64
    };

    let response = ApiResponse {
        success: true,
        data: HealthResponse {
            status: "healthy".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            models_loaded: service.get_model_count().await,
            cache_size: service.get_cache_size().await,
            uptime_seconds: uptime,
            total_requests: stats.total_requests,
            cache_hit_rate,
        },
        processing_time_ms: 0,
        error: None,
    };

    Ok(warp::reply::json(&response))
}

/// Очистка кэша
pub async fn cache_clear_handler(
    service: Arc<RwLock<ClassificationService>>,
) -> Result<Json, Rejection> {
    let service = service.read().await;
    let cleared = service.clear_cache().await;

    let response = ApiResponse {
        success: true,
        data: serde_json::json!({
            "cleared_entries": cleared,
            "message": "Cache cleared successfully"
        }),
        processing_time_ms: 0,
        error: None,
    };

    Ok(warp::reply::json(&response))
}
