FROM python:3.11-slim

# Create non-root user (UID 1000) required by Hugging Face Spaces
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ARTIFACTS_ROOT=/tmp/qualora/artifacts \
    MVTEC_ROOT=/tmp/qualora/mvtec_anomaly_detection

WORKDIR /home/user/app

# Install lightweight CPU PyTorch + FastAPI dependencies
COPY --chown=user requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt \
        "fastapi>=0.115.0" \
        "uvicorn[standard]>=0.32.0" \
        "python-multipart>=0.0.12" \
        "huggingface_hub>=0.26.0"

# Pre-cache ResNet18 & WideResNet50_2 weights so PaDiM & PatchCore load instantly
RUN python -c "import torchvision.models as m; m.resnet18(weights=m.ResNet18_Weights.IMAGENET1K_V1); m.wide_resnet50_2(weights=m.Wide_ResNet50_2_Weights.IMAGENET1K_V1)"

COPY --chown=user src ./src
COPY --chown=user backend ./backend
COPY --chown=user results/evaluation ./results/evaluation
COPY --chown=user docs/Evaluation_Comparison_Summary.md ./docs/Evaluation_Comparison_Summary.md

EXPOSE 7860

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
