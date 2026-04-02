"""
FastAPI application - Serving the fine-tuned AraBERT model
API للخدمة والتنبؤ بـ النموذج المدرب
"""
import logging
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import settings

logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="Arabic BERT LoRA API",
    description="نموذج BERT العربي المدرب بـ LoRA للتصنيف النصي",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Pydantic Models ====================

class TextInput(BaseModel):
    """نموذج إدخال النص"""
    text: str = Field(..., description="النص العربي للتصنيف", min_length=1)
    return_probabilities: Optional[bool] = Field(False, description="إرجاع احتمالية كل فئة")


class BatchTextInput(BaseModel):
    """نموذج إدخال نصوص متعددة"""
    texts: List[str] = Field(..., description="قائمة النصوص", min_items=1)
    return_probabilities: Optional[bool] = Field(False, description="إرجاع الاحتمالات")


class PredictionResponse(BaseModel):
    """نموذج استجابة التنبؤ"""
    text: str = Field(..., description="النص المُدخل")
    prediction: int = Field(..., description="الفئة المتنبأ بها (0 أو 1)")
    confidence: float = Field(..., description="ثقة التنبؤ (0-1)")
    label: str = Field(..., description="اسم الفئة")
    probabilities: Optional[dict] = Field(None, description="احتمالية كل فئة")


class BatchPredictionResponse(BaseModel):
    """نموذج استجابة التنبؤ للدفعة"""
    predictions: List[PredictionResponse]
    processing_time_seconds: float


class HealthResponse(BaseModel):
    """نموذج استجابة الصحة"""
    status: str
    model: str
    device: str


# ==================== Global Variables ====================

class ModelManager:
    """إدارة تحميل النموذج والـ tokenizer"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        logger.info("Loading model and tokenizer...")
        
        try:
            # تحميل النموذج من الـ checkpoint
            model_path = settings.output_dir + "/final_model"
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
            
            # نقل إلى GPU إذا متاح
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
            self.model.eval()  # وضع Evaluation
            
            self._initialized = True
            logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            self.model = None
            self.tokenizer = None
    
    def is_ready(self) -> bool:
        """التحقق من جاهزية النموذج"""
        return self.model is not None and self.tokenizer is not None


model_manager = ModelManager()


# ==================== Health Check ====================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """فحص صحة النظام"""
    return HealthResponse(
        status="healthy" if model_manager.is_ready() else "loading",
        model=settings.model_name,
        device=str(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    )


# ==================== Prediction Endpoints ====================

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: TextInput):
    """
    التنبؤ لنص واحد
    
    Args:
        request: إدخال يحتوي على النص
        
    Returns:
        التنبؤ مع الثقة
    """
    if not model_manager.is_ready():
        raise HTTPException(
            status_code=503,
            detail="النموذج لم يُحمّل بعد. حاول لاحقاً."
        )
    
    try:
        # Tokenization
        inputs = model_manager.tokenizer(
            request.text,
            padding=True,
            truncation=True,
            max_length=settings.max_seq_length,
            return_tensors="pt"
        )
        
        inputs = {k: v.to(model_manager.device) for k, v in inputs.items()}
        
        # Prediction
        with torch.no_grad():
            outputs = model_manager.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            prediction = torch.argmax(logits, dim=-1).item()
        
        # استخراج الثقة والاحتمالات
        confidence = float(probabilities[0][prediction].item())
        probs_dict = None
        
        if request.return_probabilities:
            probs_dict = {
                "negative": float(probabilities[0][0].item()),
                "positive": float(probabilities[0][1].item())
            }
        
        # تحويل الرقم إلى اسم الفئة
        label = "إيجابي" if prediction == 1 else "سلبي"
        
        return PredictionResponse(
            text=request.text,
            prediction=prediction,
            confidence=confidence,
            label=label,
            probabilities=probs_dict
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"خطأ في التنبؤ: {str(e)}")


@app.post("/predict_batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchTextInput):
    """
    التنبؤ لنصوص متعددة
    
    Args:
        request: قائمة النصوص
        
    Returns:
        قائمة التنبؤات
    """
    if not model_manager.is_ready():
        raise HTTPException(
            status_code=503,
            detail="النموذج لم يُحمّل بعد"
        )
    
    import time
    start_time = time.time()
    
    try:
        predictions = []
        
        for text in request.texts:
            # Tokenization
            inputs = model_manager.tokenizer(
                text,
                padding=True,
                truncation=True,
                max_length=settings.max_seq_length,
                return_tensors="pt"
            )
            
            inputs = {k: v.to(model_manager.device) for k, v in inputs.items()}
            
            # Prediction
            with torch.no_grad():
                outputs = model_manager.model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=-1)
                prediction = torch.argmax(logits, dim=-1).item()
            
            confidence = float(probabilities[0][prediction].item())
            label = "إيجابي" if prediction == 1 else "سلبي"
            
            probs_dict = None
            if request.return_probabilities:
                probs_dict = {
                    "negative": float(probabilities[0][0].item()),
                    "positive": float(probabilities[0][1].item())
                }
            
            predictions.append(PredictionResponse(
                text=text,
                prediction=prediction,
                confidence=confidence,
                label=label,
                probabilities=probs_dict
            ))
        
        processing_time = time.time() - start_time
        
        return BatchPredictionResponse(
            predictions=predictions,
            processing_time_seconds=processing_time
        )
    
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"خطأ: {str(e)}")


# ==================== Model Info ====================

@app.get("/info")
async def get_info():
    """معلومات عن النموذج"""
    return {
        "name": "Arabic BERT with LoRA",
        "version": "1.0.0",
        "base_model": settings.model_name,
        "task": "Text Classification (Sentiment Analysis)",
        "num_labels": settings.num_labels,
        "max_sequence_length": settings.max_seq_length,
        "lora": {
            "r": 8,
            "alpha": 16,
            "dropout": 0.1
        },
        "device": str(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"),
        "status": "ready" if model_manager.is_ready() else "loading"
    }


# ==================== Server ====================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower()
    )
