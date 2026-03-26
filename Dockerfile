FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml /app/
COPY logos_adk /app/logos_adk

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[serve,postgresql]"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=3)"

ENV AGENT_CONFIG=/app/agent.yaml

CMD ["sh", "-c", "logos-adk serve --agent ${AGENT_CONFIG} --host 0.0.0.0 --port 8000"]
