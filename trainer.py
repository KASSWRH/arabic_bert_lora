"""
Training module - Complete training pipeline
حلقة التدريب الكاملة مع evaluation و logging
"""
import logging
import os
from typing import Dict, Optional, Tuple
import numpy as np
import torch
from datasets import DatasetDict
from transformers import (
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    AutoTokenizer
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

from config import settings, TrainingConfig, EvaluationConfig
from lora import LoRAModelWrapper
from data_loader import ArabicDataLoader

logger = logging.getLogger(__name__)


class ArabicBERTTrainer:
    """
    نظام التدريب الكامل لـ AraBERT مع LoRA
    """
    
    def __init__(self, dataset: DatasetDict = None):
        """
        تهيئة المدرب
        
        Args:
            dataset: DatasetDict يحتوي على train/validation/test
        """
        self.dataset = dataset
        self.model_wrapper = None
        self.trainer = None
        self.results = {}
        
        logger.info("Initializing ArabicBERTTrainer")
    
    def setup_model(self):
        """إعداد النموذج مع LoRA"""
        logger.info("Setting up model with LoRA")
        
        self.model_wrapper = LoRAModelWrapper(
            model_name=settings.model_name,
            num_labels=settings.num_labels
        )
        
        self.model_wrapper.apply_lora()
        logger.info("Model setup complete")
    
    def compute_metrics(self, eval_pred) -> Dict:
        """
        حساب المقاييس أثناء التقييم
        
        يتم استدعاء هذه الدالة تلقائياً أثناء التقييم
        """
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        metrics = {
            "accuracy": accuracy_score(labels, predictions),
            "precision": precision_score(labels, predictions, zero_division=0),
            "recall": recall_score(labels, predictions, zero_division=0),
            "f1": f1_score(labels, predictions, zero_division=0),
        }
        
        return metrics
    
    def get_training_arguments(self) -> TrainingArguments:
        """إعداد معاملات التدريب"""
        return TrainingArguments(
            output_dir=settings.output_dir,
            num_train_epochs=settings.num_epochs,
            per_device_train_batch_size=settings.batch_size,
            per_device_eval_batch_size=settings.batch_size,
            warmup_steps=settings.warmup_steps,
            weight_decay=TrainingConfig.WEIGHT_DECAY,
            learning_rate=settings.learning_rate,
            
            # Optimization
            optim=TrainingConfig.OPTIMIZER,
            max_grad_norm=settings.max_grad_norm,
            gradient_accumulation_steps=TrainingConfig.GRADIENT_ACCUMULATION_STEPS,
            
            # Learning rate scheduler
            lr_scheduler_type=TrainingConfig.SCHEDULER_TYPE,
            
            # Logging & Saving
            logging_dir=os.path.join(settings.output_dir, "logs"),
            logging_steps=settings.logging_steps,
            save_steps=settings.save_steps,
            eval_steps=settings.eval_steps,
            save_strategy=TrainingConfig.SAVE_STRATEGY,
            evaluation_strategy=TrainingConfig.EVALUATION_STRATEGY,
            
            # Best Model
            metric_for_best_model=TrainingConfig.METRIC_FOR_BEST_MODEL,
            greater_is_better=TrainingConfig.GREATER_IS_BETTER,
            load_best_model_at_end=TrainingConfig.LOAD_BEST_MODEL_AT_END,
            
            # Device & Precision
            fp16=settings.use_mixed_precision,
            device_map="auto",
            
            # Seeding
            seed=settings.seed,
        )
    
    def train(self, dataset: Optional[DatasetDict] = None):
        """
        تشغيل حلقة التدريب
        
        Args:
            dataset: البيانات (أو تستخدم self.dataset)
        """
        if dataset is not None:
            self.dataset = dataset
        
        if self.dataset is None:
            logger.error("No dataset provided")
            return
        
        logger.info("Starting training...")
        
        # إعداد النموذج إذا لم يتم إعداده
        if self.model_wrapper is None:
            self.setup_model()
        
        # إعداد معاملات التدريب
        training_args = self.get_training_arguments()
        
        # إنشاء Trainer
        self.trainer = Trainer(
            model=self.model_wrapper.get_model(),
            args=training_args,
            train_dataset=self.dataset["train"],
            eval_dataset=self.dataset["validation"],
            compute_metrics=self.compute_metrics,
            callbacks=[
                EarlyStoppingCallback(
                    early_stopping_patience=3,
                    early_stopping_threshold=0.001
                )
            ]
        )
        
        # تشغيل التدريب
        try:
            train_result = self.trainer.train()
            self.results['train'] = train_result
            logger.info(f"Training complete: {train_result}")
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise
    
    def evaluate(self, split: str = "test") -> Dict:
        """
        تقييم النموذج على مجموعة بيانات
        
        Args:
            split: "test" أو "validation"
            
        Returns:
            قاموس بـ metrics
        """
        if self.trainer is None:
            logger.error("Trainer not initialized")
            return {}
        
        logger.info(f"Evaluating on {split} set...")
        
        eval_dataset = self.dataset[split]
        
        # تقييم
        eval_result = self.trainer.evaluate(eval_dataset=eval_dataset)
        self.results[split] = eval_result
        
        logger.info(f"Evaluation results: {eval_result}")
        return eval_result
    
    def predict(self, texts: list) -> np.ndarray:
        """
        التنبؤ على نصوص جديدة
        
        Args:
            texts: قائمة النصوص العربية
            
        Returns:
            التنبؤات (class IDs)
        """
        if self.trainer is None:
            logger.error("Trainer not initialized")
            return np.array([])
        
        # Tokenize
        tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=settings.max_seq_length,
            return_tensors="pt"
        )
        
        # Predict
        with torch.no_grad():
            outputs = self.trainer.model(**inputs)
            predictions = np.argmax(outputs.logits.cpu().numpy(), axis=1)
        
        logger.info(f"Made predictions for {len(texts)} texts")
        return predictions
    
    def generate_classification_report(self, split: str = "test"):
        """
        توليد تقرير تصنيف شامل
        
        Args:
            split: "test" أو "validation"
        """
        logger.info(f"Generating classification report for {split} set...")
        
        # الحصول على التنبؤات
        predictions = self.trainer.predict(self.dataset[split])
        pred_labels = np.argmax(predictions.predictions, axis=1)
        true_labels = self.dataset[split]["label"]
        
        # طباعة التقرير
        report = classification_report(
            true_labels,
            pred_labels,
            output_dict=False,
            zero_division=0
        )
        
        logger.info(f"\nClassification Report:\n{report}")
        
        return report
    
    def plot_confusion_matrix(self, split: str = "test"):
        """
        رسم مصفوفة الالتباس
        
        Args:
            split: "test" أو "validation"
        """
        logger.info(f"Plotting confusion matrix for {split} set...")
        
        # الحصول على التنبؤات
        predictions = self.trainer.predict(self.dataset[split])
        pred_labels = np.argmax(predictions.predictions, axis=1)
        true_labels = self.dataset[split]["label"]
        
        # حساب المصفوفة
        cm = confusion_matrix(true_labels, pred_labels)
        
        # الرسم
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            cbar=True,
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive']
        )
        plt.title(f'Confusion Matrix - {split.capitalize()} Set')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # حفظ الرسم
        output_path = os.path.join(settings.output_dir, f'confusion_matrix_{split}.png')
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {output_path}")
        plt.close()
    
    def save_model(self, output_dir: Optional[str] = None):
        """
        حفظ النموذج والـ tokenizer
        
        Args:
            output_dir: مجلد الحفظ
        """
        if output_dir is None:
            output_dir = os.path.join(settings.output_dir, "final_model")
        
        logger.info(f"Saving model to {output_dir}")
        
        # حفظ LoRA weights فقط (صغير!)
        self.model_wrapper.save_lora_weights(output_dir)
        
        # حفظ tokenizer
        tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
        tokenizer.save_pretrained(output_dir)
        
        # حفظ config
        self.model_wrapper.model.config.save_pretrained(output_dir)
        
        logger.info("Model saved successfully")
    
    def get_training_summary(self) -> Dict:
        """الحصول على ملخص التدريب"""
        summary = {
            "model": settings.model_name,
            "num_labels": settings.num_labels,
            "num_epochs": settings.num_epochs,
            "batch_size": settings.batch_size,
            "learning_rate": settings.learning_rate,
            "lora_r": 8,
            "lora_alpha": 16,
            "results": self.results
        }
        
        return summary


def train_arabic_bert_model(
    dataset: DatasetDict,
    model_name: str = settings.model_name
) -> Tuple[ArabicBERTTrainer, Dict]:
    """
    دالة مساعدة لتدريب النموذج بسرعة
    
    Args:
        dataset: بيانات التدريب
        model_name: اسم النموذج
        
    Returns:
        tuple من (trainer, results)
    """
    logger.info("Starting Arabic BERT training pipeline")
    
    # إنشاء مدرب
    trainer = ArabicBERTTrainer(dataset=dataset)
    
    # تدريب
    trainer.train()
    
    # تقييم
    test_results = trainer.evaluate(split="test")
    
    # توليد تقارير
    trainer.generate_classification_report(split="test")
    trainer.plot_confusion_matrix(split="test")
    
    # حفظ
    trainer.save_model()
    
    logger.info("Training pipeline complete")
    
    return trainer, test_results
