FROM python:3.12-slim

LABEL org.opencontainers.image.title="AutoValue Monitor"
LABEL org.opencontainers.image.description="Automotive Model Monitoring and Risk Analytics"
LABEL org.opencontainers.image.authors="Sohaib Amal"
LABEL org.opencontainers.image.version="1.0.0"

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY requirements-dashboard.txt .

RUN pip install --no-cache-dir -r requirements-dashboard.txt

COPY dashboard/app.py dashboard/app.py

COPY .streamlit/config.toml .streamlit/config.toml

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/reports /app/data/processed \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)"

ENTRYPOINT ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501"]