FROM python:3.13.7-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42 MPLCONFIGDIR=/tmp/mkt-matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps .
COPY config ./config
COPY models ./models
EXPOSE 8000
CMD ["uvicorn", "mkt.api:app", "--host", "0.0.0.0", "--port", "8000"]
