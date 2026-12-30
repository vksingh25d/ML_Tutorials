FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.128.0 uvicorn==0.40.0 onnxruntime numpy
COPY serve_api.py .
COPY models/churn_mlp.onnx models/
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "serve_api:app", "--host", "0.0.0.0", "--port", "8000"]
