# CPU image by default. For GPU, base on pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime and
# give the service a GPU in compose or Kubernetes.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install -r requirements.txt
# Bake the weights into the image so cold starts never download them at runtime.
RUN python -c "import torchxrayvision as xrv; xrv.models.DenseNet(weights='densenet121-res224-all')"
COPY server.py .
RUN mkdir -p /app/eval
EXPOSE 8001
HEALTHCHECK --interval=15s --timeout=3s CMD curl -fs http://localhost:8001/healthz || exit 1
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
