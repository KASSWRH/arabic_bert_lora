"""
Data processing and preparation module
معالجة البيانات العربية وتحضيرها للتدريب
"""
import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

from config import settings, DataConfig

logger = logging.getLogger(__name__)


class ArabicTextPreprocessor:
    """معالجة النصوص العربية"""
    
    def __init__(self):
        """تهيئة المعالج"""
        logger.info("Initializing Arabic Text Preprocessor")
        
        # الأحرف الخاصة العربية التي يجب التعامل معها
        self.diacritics = [
            '\u064b',  # FATHATAN
            '\u064c',  # DAMMATAN
            '\u064d',  # KASRATAN
            '\u064e',  # FATHA
            '\u064f',  # DAMMA
            '\u0650',  # KASRA
            '\u0651',  # SHADDA
            '\u0652',  # SUKUN
        ]
    
    def remove_diacritics(self, text: str) -> str:
        """إزالة الحركات العربية"""
        for diacritic in self.diacritics:
            text = text.replace(diacritic, '')
        return text
    
    def clean_text(self, text: str) -> str:
        """تنظيف النص"""
        # إزالة الحركات
        text = self.remove_diacritics(text)
        
        # إزالة المسافات الزائدة
        text = ' '.join(text.split())
        
        # تحويل لحروف صغيرة إذا لزم
        if DataConfig.LOWERCASE:
            text = text.lower()
        
        return text
    
    def preprocess_texts(self, texts: List[str]) -> List[str]:
        """معالجة قائمة نصوص"""
        return [self.clean_text(text) for text in texts]


class ArabicDataLoader:
    """تحميل وتجهيز البيانات العربية"""
    
    def __init__(self):
        """تهيئة محمّل البيانات"""
        self.tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
        self.preprocessor = ArabicTextPreprocessor()
        logger.info(f"Tokenizer loaded: {settings.model_name}")
    
    def load_from_csv(
        self,
        file_path: str,
        text_column: str,
        label_column: str
    ) -> pd.DataFrame:
        """
        تحميل البيانات من ملف CSV
        
        Args:
            file_path: مسار الملف
            text_column: اسم عمود النصوص
            label_column: اسم عمود التصنيفات
            
        Returns:
            DataFrame مع البيانات
        """
        logger.info(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        
        # التحقق من الأعمدة
        assert text_column in df.columns, f"Column {text_column} not found"
        assert label_column in df.columns, f"Column {label_column} not found"
        
        logger.info(f"Loaded {len(df)} samples")
        return df
    
    def load_from_dict(
        self,
        texts: List[str],
        labels: List[int]
    ) -> pd.DataFrame:
        """
        تحميل البيانات من dictionaries
        
        Args:
            texts: قائمة النصوص
            labels: قائمة التصنيفات
            
        Returns:
            DataFrame
        """
        assert len(texts) == len(labels), "Texts and labels must have same length"
        
        df = pd.DataFrame({
            'text': texts,
            'label': labels
        })
        
        logger.info(f"Loaded {len(df)} samples from dict")
        return df
    
    def split_data(
        self,
        df: pd.DataFrame,
        train_size: float = settings.train_split,
        test_size: float = settings.test_split,
        random_state: int = settings.seed
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        تقسيم البيانات إلى train/val/test
        
        Args:
            df: DataFrame بالبيانات الكاملة
            train_size: نسبة التدريب
            test_size: نسبة الاختبار
            random_state: seed للعشوائية
            
        Returns:
            tuple من (train_df, val_df, test_df)
        """
        val_size = 1 - train_size - test_size
        
        # تقسيم أولي: train + temp
        train_df, temp_df = train_test_split(
            df,
            test_size=(test_size + val_size),
            random_state=random_state,
            stratify=df['label']
        )
        
        # تقسيم temp إلى val و test
        val_df, test_df = train_test_split(
            temp_df,
            test_size=test_size / (test_size + val_size),
            random_state=random_state,
            stratify=temp_df['label']
        )
        
        logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def tokenize_texts(
        self,
        texts: List[str],
        labels: List[int]
    ) -> Dict:
        """
        تحويل النصوص إلى tokens
        
        Args:
            texts: قائمة النصوص
            labels: قائمة التصنيفات
            
        Returns:
            قاموس بـ input_ids و attention_mask و labels
        """
        # تنظيف النصوص أولاً
        texts = self.preprocessor.preprocess_texts(texts)
        
        # Tokenization
        encodings = self.tokenizer(
            texts,
            max_length=settings.max_seq_length,
            padding=DataConfig.PADDING,
            truncation=DataConfig.TRUNCATION,
            return_tensors=None,  # سيتحول لـ tensors لاحقاً
        )
        
        encodings['label'] = labels
        
        logger.info(f"Tokenized {len(texts)} texts")
        return encodings
    
    def create_datasets(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame
    ) -> DatasetDict:
        """
        إنشاء HuggingFace Datasets من DataFrames
        
        Args:
            train_df: بيانات التدريب
            val_df: بيانات التحقق
            test_df: بيانات الاختبار
            
        Returns:
            DatasetDict يحتوي على train, validation, test
        """
        # تحويل كل split
        train_encodings = self.tokenize_texts(
            train_df['text'].tolist(),
            train_df['label'].tolist()
        )
        
        val_encodings = self.tokenize_texts(
            val_df['text'].tolist(),
            val_df['label'].tolist()
        )
        
        test_encodings = self.tokenize_texts(
            test_df['text'].tolist(),
            test_df['label'].tolist()
        )
        
        # إنشاء Datasets
        train_dataset = Dataset.from_dict(train_encodings)
        val_dataset = Dataset.from_dict(val_encodings)
        test_dataset = Dataset.from_dict(test_encodings)
        
        # إرجاع DatasetDict
        dataset_dict = DatasetDict({
            'train': train_dataset,
            'validation': val_dataset,
            'test': test_dataset
        })
        
        logger.info(f"Created datasets: {dataset_dict}")
        
        return dataset_dict
    
    def prepare_dataset(
        self,
        data_source: str,
        source_type: str = "csv",
        text_column: str = "text",
        label_column: str = "label",
        **kwargs
    ) -> DatasetDict:
        """
        Pipeline كامل: تحميل → تقسيم → tokenize
        
        Args:
            data_source: مسار الملف أو البيانات
            source_type: نوع المصدر ("csv", "dict", etc)
            text_column: اسم عمود النصوص
            label_column: اسم عمود التصنيفات
            
        Returns:
            DatasetDict جاهز للتدريب
        """
        logger.info(f"Preparing dataset from {data_source}")
        
        # تحميل البيانات
        if source_type == "csv":
            df = self.load_from_csv(data_source, text_column, label_column)
        elif source_type == "dict":
            texts = kwargs.get('texts', [])
            labels = kwargs.get('labels', [])
            df = self.load_from_dict(texts, labels)
        else:
            raise ValueError(f"Unknown source type: {source_type}")
        
        # تقسيم
        train_df, val_df, test_df = self.split_data(df)
        
        # إنشاء Datasets
        dataset_dict = self.create_datasets(train_df, val_df, test_df)
        
        logger.info("Dataset preparation complete")
        
        return dataset_dict


# مثال على بيانات اختبارية
SAMPLE_ARABIC_TEXTS = [
    ("هذا المنتج رائع جداً، أنا راضٍ جداً عنه", 1),
    ("جودة سيئة جداً، لم أعجب به", 0),
    ("ممتاز، أنصح به للجميع", 1),
    ("لا أنصح بهذا المنتج، خيبة آمال", 0),
    ("منتج عادي، لا بأس به", 1),
    ("رهيب جداً، ضيعت فلوسي", 0),
    ("أفضل شراء ممكن، شكراً", 1),
    ("محبط جداً، لن أشتري منهم ثانية", 0),
]


def get_sample_dataset() -> DatasetDict:
    """الحصول على dataset عينة للاختبار"""
    texts = [item[0] for item in SAMPLE_ARABIC_TEXTS]
    labels = [item[1] for item in SAMPLE_ARABIC_TEXTS]
    
    loader = ArabicDataLoader()
    return loader.prepare_dataset(
        data_source="dict",
        source_type="dict",
        texts=texts,
        labels=labels
    )
