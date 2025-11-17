FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_HOME=/app

WORKDIR ${APP_HOME}

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        tesseract-ocr \
        libgl1 \
        libglib2.0-0 \
        build-essential \
        pkg-config \
        libsm6 \
        libxext6 \
        libxrender-dev && \
    rm -rf /var/lib/apt/lists/*

COPY services/ocr_facematch/requirements.txt requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY services services

EXPOSE 8080

CMD ["uvicorn", "services.ocr_facematch.api.app:app", "--host", "0.0.0.0", "--port", "8080"]

