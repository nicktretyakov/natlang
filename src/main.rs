mod api;
mod models;
mod services;

use anyhow::Result;
use models::distilbert::{DistilBERTSentimentModel, VotingStrategy};
use models::model_trait::{AggregationStrategy, ModelConfig};
use services::classification::ClassificationService;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};
use warp::Filter;

#[tokio::main]
async fn main() -> Result<()> {
    // Инициализация логгирования
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::new(
            std::env::var("RUST_LOG").unwrap_or_else(|_| "natlang=info,warn".into()),
        ))
        .with(tracing_subscriber::fmt::layer())
        .init();

    tracing::info!(
        "🚀 Запуск NatLang Sentiment Classifier v{}", 
       env!("CARGO_PKG_VERSION"))
    ;

    // Инициализация сервиса
    let strategy: Arc<dyn AggregationStrategy> = Arc::new(VotingStrategy::new(0.5));
    let service = Arc::new(RwLock::new(ClassificationService::new(strategy)));

    // Загрузка моделей
    let config = ModelConfig {
        model_id: "distilbert-base-uncased-finetuned-sst-2-english".to_string(),
        max_length: 512,
        use_gpu: false,
        batch_size: 32,
    };

    tracing::info!("📥 Загрузка модели DistilBERT...");

    match DistilBERTSentimentModel::new(config).await {
        Ok(model) => {
            service.write().await.register_model(Arc::new(model)).await;
            tracing::info!("✅ Модель успешно загружена");
        }
        Err(e) => {
            tracing::error!("❌ Ошибка загрузки модели: {}", e);
            tracing::warn!("Запуск без моделей - API будет возвращать ошибки");
        }
    }

    // Создание фильтров API
    let service_filter = warp::any().map(move || Arc::clone(&service));

    // CORS
    let cors = warp::cors()
        .allow_any_origin()
        .allow_method("GET")
        .allow_method("POST")
        .allow_method("DELETE")
        .allow_header("content-type")
        .allow_header("authorization");

    // Маршруты
    let analyze_route = warp::path!("api" / "v1" / "analyze")
        .and(warp::post())
        .and(warp::body::json())
        .and(service_filter.clone())
        .and_then(api::handlers::analyze_handler);

    let health_route = warp::path!("api" / "v1" / "health")
        .and(warp::get())
        .and(service_filter.clone())
        .and_then(api::handlers::health_handler);

    let cache_clear_route = warp::path!("api" / "v1" / "cache" / "clear")
        .and(warp::post())
        .and(service_filter)
        .and_then(api::handlers::cache_clear_handler);

    let routes = analyze_route
        .or(health_route)
        .or(cache_clear_route)
        .with(cors)
        .with(warp::log("api"));

    // Запуск сервера
    let addr = ([127, 0, 0, 1], 3030);
    // Исправление: используем строку напрямую вместо кортежа
    tracing::info!("📡 Сервер запущен на http://127.0.0.1:3030");
    tracing::info!("📖 API endpoints:");
    tracing::info!("   POST /api/v1/analyze - Анализ текста");
    tracing::info!("   GET  /api/v1/health  - Health check");
    tracing::info!("   POST /api/v1/cache/clear - Очистка кэша");

    warp::serve(routes).run(addr).await;

    Ok(())
}
