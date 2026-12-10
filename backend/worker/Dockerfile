FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HOME=/cache/huggingface
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY worker/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY worker/app.py ./app.py
COPY models/minilm_lr.json models/hybrid.json models/hybrid_text.json ./models/
ENV MODEL_DIR=/app/models
RUN useradd --create-home --uid 10001 beyond && mkdir -p /cache/huggingface && chown -R beyond:beyond /cache
USER beyond
EXPOSE 8001
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
