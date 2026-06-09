import os
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from faster_whisper import WhisperModel


app = FastAPI(title="Smart Meeting Assistant Transcription Service")


@lru_cache(maxsize=1)
def get_model() -> WhisperModel:
    model_size = os.getenv("WHISPER_MODEL_SIZE", "small")
    device = os.getenv("WHISPER_DEVICE", "cpu")
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    return WhisperModel(model_size, device=device, compute_type=compute_type)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "recording").suffix or ".audio"

    try:
      with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
          temp_path = temp_file.name
          while chunk := await file.read(1024 * 1024):
              temp_file.write(chunk)

      segments, info = get_model().transcribe(temp_path, vad_filter=True)
      normalized_segments = [
          {
              "start": float(segment.start),
              "end": float(segment.end),
              "text": segment.text.strip(),
          }
          for segment in segments
          if segment.text.strip()
      ]
      text = " ".join(segment["text"] for segment in normalized_segments)

      return {
          "text": text,
          "segments": normalized_segments,
          "language": info.language,
      }
    except Exception as exc:
      raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
      if "temp_path" in locals():
          Path(temp_path).unlink(missing_ok=True)

