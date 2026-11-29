FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN mkdir -p "/D:/Financial_Fraud_MLOps" && \
    ln -s /app/mlartifacts "/D:/Financial_Fraud_MLOps/mlartifacts"

COPY requirements-api.txt .


RUN pip install --no-cache-dir --timeout=300 --retries=10 -r requirements-api.txt

RUN pip install --no-cache-dir --no-deps xgboost==2.1.3

COPY . .

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
