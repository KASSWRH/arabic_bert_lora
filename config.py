"""
Configuration module for Arabic BERT LoRA Fine-tuning
"""
import os
import logging
from pathlib import Path
from pydantic_settings import BaseSettings
from typing import Optional, List


class Settings(BaseSettings):
    """Application settings from environment variables"""
    
    # Model Configuration
    model_name: str = "aubmindlab/bert-base-arabertv2"
    task_name: str = "arabic_text_classification"
    num_labels: int = 2
    
    # Training Configuration
    learning_rate: float = 3e-4
    batch_size: int = 16
    num_epochs: int = 3
    warmup_steps: int = 500
    max_seq_length: int = 512
    
    # LoRA Configuration
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    target_modules: List[str] = ["query", "value"]
    
    # Data Configuration
    train_split: float = 0.8
    validation_split: float = 0.1
    test_split: float = 0.1
    seed: int = 42
    
    # Paths
    data_dir: str = "./data"
    model_dir: str = "./models"
    checkpoint_dir: str = "./checkpoints"
    output_dir: str = "./results"
    
    # Device Configuration
    device: str = "cuda"
    use_mixed_precision: bool = True
    max_grad_norm: float = 1.0
    
    # Logging
    log_level: str = "INFO"
    save_steps: int = 100
    eval_steps: int = 50
    logging_steps: int = 10
    
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Initialize settings
settings = Settings()

# Create directories if not exist
Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
Path(settings.model_dir).mkdir(parents=True, exist_ok=True)
Path(settings.checkpoint_dir).mkdir(parents=True, exist_ok=True)
Path(settings.output_dir).mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


class TrainingConfig:
    """Training-specific configuration"""
    
    # Learning rate scheduler
    SCHEDULER_TYPE = "linear"
    
    # Optimizer
    OPTIMIZER = "adamw_8bit"  # Memory-efficient
    WEIGHT_DECAY = 0.01
    
    # Gradient accumulation
    GRADIENT_ACCUMULATION_STEPS = 1
    
    # Model saving strategy
    SAVE_STRATEGY = "steps"
    EVALUATION_STRATEGY = "steps"
    
    # Metrics
    METRIC_FOR_BEST_MODEL = "f1"
    GREATER_IS_BETTER = True
    LOAD_BEST_MODEL_AT_END = True


class DataConfig:
    """Data-specific configuration"""
    
    # Preprocessing
    LOWERCASE = True
    STRIP_ACCENTS = True
    REMOVE_SPECIAL_CHARS = False
    
    # Tokenization
    PADDING = "max_length"
    TRUNCATION = True
    
    # Data augmentation (optional)
    USE_DATA_AUGMENTATION = False
    AUGMENTATION_PROBABILITY = 0.3


class EvaluationConfig:
    """Evaluation metrics configuration"""
    
    METRICS = [
        "accuracy",
        "precision",
        "recall",
        "f1"
    ]
    
    THRESHOLD_FOR_POSITIVE_CLASS = 0.5
    
    GENERATE_CONFUSION_MATRIX = True
    GENERATE_CLASSIFICATION_REPORT = True
    GENERATE_ROC_CURVE = True


class LoRAConfig:
    """LoRA-specific configuration"""
    
    # LoRA parameters
    R = settings.lora_r
    ALPHA = settings.lora_alpha
    DROPOUT = settings.lora_dropout
    BIAS = "none"
    TASK_TYPE = "CAUSAL_LM"
    
    # Target modules for different models
    TARGET_MODULES_BERT = ["query", "value"]
    TARGET_MODULES_LLAMA = ["q_proj", "v_proj", "k_proj", "o_proj"]
    
    # LoRA+ configuration (advanced)
    USE_LORA_PLUS = False
    LORA_PLUS_LR_RATIO = 16
