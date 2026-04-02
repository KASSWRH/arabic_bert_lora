# استخدام صورة PyTorch الرسمية
FROM pytorch/pytorch:2.1.1-cuda12.1-runtime-ubuntu22.04

# تعيين مجلد العمل
WORKDIR /app

# تثبيت المتطلبات النظام
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    git \
    && rm -rf /var/lib/apt/lists/*

# نسخ ملف المتطلبات
COPY requirements.txt .

# تثبيت المكتبات Python
RUN pip install --no-cache-dir -r requirements.txt

# نسخ كود المشروع
COPY . .

# تعريض الـ port
EXPOSE 8000

# أمر التشغيل (API)
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
