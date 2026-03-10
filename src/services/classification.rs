use crate::models::model_trait::*;
use anyhow::Result;
use dashmap::DashMap;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::RwLock;
use tracing::{info, instrument};

/// Сервис классификации с кэшированием
pub struct ClassificationService {
    models: Arc<RwLock<Vec<Arc<dyn SentimentModel>>>>,
    cache: Arc<DashMap<String, ClassificationResult>>,
    strategy: Arc<dyn AggregationStrategy>,
    stats: Arc<RwLock<ServiceStats>>,
}

/// Статистика сервиса
#[derive(Debug, Clone)]
pub struct ServiceStats {
    pub total_requests: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub total_processing_time_ms: u64,
    pub started_at: std::time::SystemTime,
}

impl Default for ServiceStats {
    fn default() -> Self {
        Self {
            total_requests: 0,
            cache_hits: 0,
            cache_misses: 0,
            total_processing_time_ms: 0,
            started_at: std::time::SystemTime::now(),
        }
    }
}

impl ClassificationService {
    pub fn new(strategy: Arc<dyn AggregationStrategy>) -> Self {
        Self {
            models: Arc::new(RwLock::new(Vec::new())),
            cache: Arc::new(DashMap::new()),
            strategy,
            stats: Arc::new(RwLock::new(ServiceStats::default())),
        }
    }

    pub async fn register_model(&self, model: Arc<dyn SentimentModel>) {
        let mut models = self.models.write().await;
        info!("📦 Регистрация модели: {}", model.name());
        models.push(model);
    }

    #[instrument(name = "classify_single", skip(self))]
    pub async fn classify(&self, text: &str) -> Result<ClassificationResult> {
        let start = Instant::now();

        // Проверка кэша
        if let Some(cached) = self.cache.get(text) {
            let mut stats = self.stats.write().await;
            stats.cache_hits += 1;
            stats.total_requests += 1;
            return Ok(cached.value().clone());
        }

        let mut stats = self.stats.write().await;
        stats.cache_misses += 1;
        stats.total_requests += 1;
        drop(stats);

        // Получение предсказаний от всех моделей
        let models = self.models.read().await;
        let mut all_results = Vec::new();

        for model in models.iter() {
            match model.predict(text).await {
                Ok(result) => all_results.push(result),
                Err(e) => tracing::warn!("Модель {} ошиблась: {}", model.name(), e),
            }
        }

        if all_results.is_empty() {
            anyhow::bail!("No models produced results");
        }

        // Агрегация
        let aggregated = self.strategy.aggregate(all_results);

        // Кэширование
        self.cache.insert(text.to_string(), aggregated.clone());

        // Обновление статистики
        let mut stats = self.stats.write().await;
        stats.total_processing_time_ms += start.elapsed().as_millis() as u64;

        Ok(aggregated)
    }

    pub async fn classify_batch(&self, texts: Vec<String>) -> Result<Vec<ClassificationResult>> {
        let mut results = Vec::new();
        for text in texts {
            let result = self.classify(&text).await?;
            results.push(result);
        }
        Ok(results)
    }

    pub async fn clear_cache(&self) -> usize {
        let count = self.cache.len();
        self.cache.clear();
        info!("🗑️ Кэш очищен: {} записей", count);
        count
    }

    pub async fn get_stats(&self) -> ServiceStats {
        self.stats.read().await.clone()
    }

    pub async fn get_cache_size(&self) -> usize {
        self.cache.len()
    }

    pub async fn get_model_count(&self) -> usize {
        self.models.read().await.len()
    }
}
