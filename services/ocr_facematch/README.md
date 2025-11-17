# OCR FaceMatch Microservice

Python FastAPI service for document OCR and face similarity checks.

## Features

- Deskew + denoise preprocessing pipeline.
- ONNX Runtime OCR with Tesseract fallback.
- Face detection + embedding + cosine similarity match.
- REST endpoints for OCR, embedding, match, and liveness stub.

## Local Development

```bash
python -m venv .venv
.venv\Scripts\activate  # or source .venv/bin/activate on Linux/Mac
pip install -r services/ocr_facematch/requirements.txt
uvicorn services.ocr_facematch.api.app:app --reload
```

## Docker

```bash
docker build -t ocr_facematch -f services/ocr_facematch/Dockerfile .
docker run -p 8080:8080 ocr_facematch
```

## API

- `POST /ocr` – form field `image`: returns extracted text.
- `POST /face/embedding` – form field `image`: returns embedding vector.
- `POST /face/match` – form fields `reference_image`, `probe_image`: returns similarity & match flag.
- `GET /liveness` – stubbed for future extension.
