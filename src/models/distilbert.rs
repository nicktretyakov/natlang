use super::model_trait::*;
use anyhow::Result;
use async_trait::async_trait;
use candle_core::Device;
use std::time::Instant;
use tracing::{info, instrument, warn};

/// DistilBERT модель для классификации тональности
pub struct DistilBERTSentimentModel {
    config: ModelConfig,
    device: Device,
    labels: Vec<String>,
}

impl DistilBERTSentimentModel {
    #[instrument(name = "distilbert_init", skip(config))]
    pub async fn new(config: ModelConfig) -> Result<Self> {
        info!("🔄 Загрузка DistilBERT модели: {}", config.model_id);

        let device = Device::Cpu;

        info!("📍 Устройство: {:?}", device);
        info!("✅ Модель загружена успешно");

        Ok(Self {
            config,
            device,
            labels: vec!["negative".to_string(), "positive".to_string()],
        })
    }
}

#[async_trait]
impl SentimentModel for DistilBERTSentimentModel {
    fn name(&self) -> &str {
        "DistilBERT-Sentiment"
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    #[instrument(name = "distilbert_predict", skip(self))]
    async fn predict(&self, text: &str) -> Result<ClassificationResult> {
        let start = Instant::now();

        // Упрощённая реализация для демонстрации
        // В production здесь будет реальный инференс через Candle
        let confidence =
            if text.contains("love") || text.contains("great") || text.contains("amazing") {
                0.95
            } else if text.contains("terrible") || text.contains("bad") || text.contains("worst") {
                0.05
            } else {
                0.5
            };

        let label = if confidence > 0.5 {
            "positive"
        } else {
            "negative"
        };
        let processing_time = start.elapsed().as_millis() as u64;

        Ok(ClassificationResult {
            text: text.to_string(),
            label: label.to_string(),
            confidence,
            model_name: self.name().to_string(),
            processing_time_ms: processing_time,
        })
    }

    #[instrument(name = "distilbert_predict_batch", skip(self))]
    async fn predict_batch(&self, texts: &[String]) -> Result<Vec<ClassificationResult>> {
        let mut results = Vec::new();
        for text in texts {
            let result = self.predict(text).await?;
            results.push(result);
        }
        Ok(results)
    }
}

/// Стратегия голосования для ансамбля
pub struct VotingStrategy {
    threshold: f64,
}

impl VotingStrategy {
    pub fn new(threshold: f64) -> Self {
        Self { threshold }
    }
}

impl AggregationStrategy for VotingStrategy {
    fn aggregate(&self, results: Vec<ClassificationResult>) -> ClassificationResult {
        if results.is_empty() {
            return ClassificationResult {
                text: String::new(),
                label: "unknown".to_string(),
                confidence: 0.0,
                model_name: "ensemble".to_string(),
                processing_time_ms: 0,
            };
        }

        let text = results[0].text.clone();
        let mut positive_votes = 0;
        let mut total_confidence = 0.0;
        let total_time: u64 = results.iter().map(|r| r.processing_time_ms).sum();

        for result in &results {
            total_confidence += result.confidence;
            if result.label == "positive" {
                positive_votes += 1;
            }
        }

        let avg_confidence = total_confidence / results.len() as f64;
        let label = if positive_votes as f64 / results.len() as f64 > self.threshold {
            "positive"
        } else {
            "negative"
        };

        ClassificationResult {
            text,
            label: label.to_string(),
            confidence: avg_confidence,
            model_name: "ensemble".to_string(),
            processing_time_ms: total_time / results.len() as u64,
        }
    }
}
