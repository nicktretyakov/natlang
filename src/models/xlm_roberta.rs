use super::trait::*;
use anyhow::{Result, Context};
use async_trait::async_trait;
use rust_bert::xlm_roberta::{XLMRobertaConfig, XLMRobertaForSequenceClassification};
use rust_bert::resources::RemoteResource;
use tch::{nn, Device};
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::instrument;

/// XLM-RoBERTa модель с поддержкой дообучения
pub struct XLMRobertaModel {
    inner: Arc<RwLock<XLMRobertaForSequenceClassification>>,
    config: ModelConfig,
    device: Device,
    var_store: Arc<RwLock<nn::VarStore>>,
}

impl XLMRobertaModel {
    #[instrument(name = "xlm_init", skip(config))]
    pub async fn new(config: ModelConfig) -> Result<Self> {
        info!("Инициализация XLM-RoBERTa модели");
        
        let device = match config.device {
            DeviceType::Cuda => Device::Cuda(0),
            _ => Device::Cpu,
        };

        let config_resource = RemoteResource::from_pretrained("xlm-roberta-base-config");
        let model_resource = RemoteResource::from_pretrained("xlm-roberta-base");
        
        let config_path = config_resource.get_local_path()?;
        let model_path = model_resource.get_local_path()?;

        let xlm_config = XLMRobertaConfig::from_file(config_path);
        let mut var_store = nn::VarStore::new(device);
        
        let model = XLMRobertaForSequenceClassification::new(
            &var_store.root(), 
            &xlm_config, 
            2
        )?;
        
        var_store.load(model_path)?;

        Ok(Self {
            inner: Arc::new(RwLock::new(model)),
            config,
            device,
            var_store: Arc::new(RwLock::new(var_store)),
        })
    }

    /// Дообучение модели (Dependency Injection)
    #[instrument(name = "xlm_finetune", skip(self, training_data))]
    pub async fn fine_tune(
        &self,
        training_data: &[(Vec<i64>, i64)],
        epochs: usize,
        learning_rate: f64,
    ) -> Result<Vec<f64>> {
        let mut var_store = self.var_store.write().await;
        let mut optimizer = nn::Adam::default().build(&var_store, learning_rate)?;
        let mut losses = Vec::new();

        for epoch in 0..epochs {
            let mut epoch_loss = 0.0;
            
            for (input_ids, label) in training_data {
                let input_tensor = tch::Tensor::from_slice(input_ids)
                    .view((1, -1))
                    .to_device(self.device);
                let label_tensor = tch::Tensor::from_slice(&[*label])
                    .to_device(self.device);

                let model = self.inner.read().await;
                let logits = model.forward_t(&input_tensor, None, None, None, false)?;
                let loss = logits.cross_entropy_for_logits(&label_tensor);
                
                optimizer.backward_step(&loss)?;
                epoch_loss += f64::from(&loss);
            }
            
            let avg_loss = epoch_loss / training_data.len() as f64;
            losses.push(avg_loss);
            info!("Epoch {}/{} - Loss: {:.4}", epoch + 1, epochs, avg_loss);
        }

        Ok(losses)
    }
}

#[async_trait]
impl ModelTrait for XLMRobertaModel {
    fn name(&self) -> &str {
        "XLM-RoBERTa"
    }

    async fn predict(&self, texts: &[String]) -> Result<Vec<ClassificationResult>> {
        // Упрощённая реализация для примера
        let results = texts
            .iter()
            .map(|text| ClassificationResult {
                text: text.clone(),
                label: if text.contains("love") { "positive" } else { "negative" }.to_string(),
                confidence: 0.85,
                model_name: self.name().to_string(),
            })
            .collect();
        
        Ok(results)
    }

    async fn predict_batch(&self, texts: Vec<String>, batch_size: usize) -> Result<Vec<ClassificationResult>> {
        self.predict(&texts).await
    }
}