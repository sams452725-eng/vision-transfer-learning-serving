FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt
COPY serving/ serving/
COPY exported/ exported/
ENV MODEL_PATH=exported/model.onnx LABELS_PATH=exported/labels.txt IMAGE_SIZE=224
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
