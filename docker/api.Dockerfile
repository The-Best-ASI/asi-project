FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# LightGBM potrzebuje OpenMP
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY constraints.txt ./
COPY requirements/preflight-s4.txt requirements/api.txt requirements/
RUN pip install -r requirements/api.txt -c constraints.txt

COPY project.yaml ./
COPY conf/base/parameters.yml conf/base/
COPY src/ src/
# pakiet pobrany z W&B przed buildem (docker/README.md)
COPY data/06_models/production_package/ data/06_models/production_package/

ENV PYTHONPATH=/app/src \
    ASI_PROJECT_ROOT=/app \
    PORT=8000

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn asi_project.api.main:app --host 0.0.0.0 --port ${PORT}"]
