FROM python:3.12-slim
# Prevents Python from buffering stdout/stderr (logs appear immediately)
ENV PYTHONUNBUFFERED=1
# HF = HuggingFace
ENV HF_HOME=/app/model_cache 

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-py3_12.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY static ./static

COPY model_cache ./model_cache
COPY tokenizer_models ./tokenizer_models
COPY chroma_db ./chroma_db

RUN useradd -m appuser && chown -R appuser /app
USER appuser

# Expose Port 10000 (Render Standard)
EXPOSE 10000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "10000"]