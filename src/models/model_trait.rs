use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// Результат классификации текста
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationResult {
    pub text: String,
    pub label: String,
    pub confidence: f64,
    pub model_name: String,
    pub processing_time_ms: u64,
}

/// Конфигурация модели
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model_id: String,
    pub max_length: usize,
    pub use_gpu: bool,
    pub batch_size: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            model_id: "distilbert-base-uncased-finetuned-sst-2-english".to_string(),
            max_length: 512,
            use_gpu: false,
            batch_size: 8,
        }
    }
}

/// Трейт для всех моделей классификации
#[async_trait]
pub trait SentimentModel: Send + Sync {
    fn name(&self) -> &str;
    async fn predict(&self, text: &str) -> Result<ClassificationResult>;
    async fn predict_batch(&self, texts: &[String]) -> Result<Vec<ClassificationResult>>;
    fn config(&self) -> &ModelConfig;
}

/// Стратегия агрегации результатов
pub trait AggregationStrategy: Send + Sync {
    fn aggregate(&self, results: Vec<ClassificationResult>) -> ClassificationResult;
}

/// Ошибка модели
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("Failed to load model: {0}")]
    LoadError(String),
    #[error("Inference failed: {0}")]
    InferenceError(String),
    #[error("Tokenization failed: {0}")]
    TokenizationError(String),
}
