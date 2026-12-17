FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY config.yaml pyproject.toml ./
COPY src ./src
# Run as a normal user; /mlflow is where the MLflow service keeps its database and artifacts.
RUN useradd --create-home app && mkdir /mlflow && chown app /mlflow
USER app
EXPOSE 8000
CMD ["uvicorn", "rul.api:app", "--host", "0.0.0.0", "--port", "8000"]
