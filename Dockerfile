# Lightweight API image serving the classical models (CPU only)
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY sms_spam_project_trained/models/*.joblib ./sms_spam_project_trained/models/
RUN uv sync --frozen --no-dev --extra api
RUN useradd --create-home appuser
USER appuser
ENV SPAM_ARTIFACTS=/app/sms_spam_project_trained
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "spamdetector.api:app", "--host", "0.0.0.0", "--port", "8000"]
