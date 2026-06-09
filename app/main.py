import asyncio
import json
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import boto3
import redis
from botocore.config import Config
from fastapi import FastAPI, File, HTTPException, UploadFile
from faster_whisper import WhisperModel


logger = logging.getLogger("transcription-service")
logging.basicConfig(level=logging.INFO)

TRANSCRIPTION_REQUEST_QUEUE = "transcription:requests"
TRANSCRIPTION_RESULT_QUEUE = "transcription:results"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(queue_consumer_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Smart Meeting Assistant Transcription Service", lifespan=lifespan)


@lru_cache(maxsize=1)
def get_model() -> WhisperModel:
    model_size = os.getenv("WHISPER_MODEL_SIZE", "small")
    device = os.getenv("WHISPER_DEVICE", "cpu")
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    return WhisperModel(model_size, device=device, compute_type=compute_type)


@lru_cache(maxsize=1)
def get_redis_client() -> redis.Redis:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
    return redis.from_url(redis_url, decode_responses=True)


@lru_cache(maxsize=1)
def get_s3_client():
    endpoint = os.getenv("SUPABASE_S3_ENDPOINT")
    access_key = os.getenv("SUPABASE_S3_ACCESS_KEY_ID")
    secret_key = os.getenv("SUPABASE_S3_SECRET_ACCESS_KEY")
    region = os.getenv("SUPABASE_S3_REGION", "us-east-1")

    if not endpoint or not access_key or not secret_key:
        raise RuntimeError("Supabase Storage S3 credentials are not configured")

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=region,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(s3={"addressing_style": "path"}),
    )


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

      return transcribe_file(temp_path)
    except Exception as exc:
      raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
      if "temp_path" in locals():
          Path(temp_path).unlink(missing_ok=True)


def transcribe_file(file_path: str) -> dict:
    segments, info = get_model().transcribe(file_path, vad_filter=True)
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


async def queue_consumer_loop() -> None:
    logger.info("Listening for transcription requests on %s", TRANSCRIPTION_REQUEST_QUEUE)
    while True:
        try:
            item = await asyncio.to_thread(
                get_redis_client().brpop,
                TRANSCRIPTION_REQUEST_QUEUE,
                0,
            )
            if not item:
                continue

            _queue_name, raw_payload = item
            payload = json.loads(raw_payload)
            await process_transcription_request(payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Failed while consuming transcription request")
            await asyncio.sleep(2)


async def process_transcription_request(payload: dict[str, Any]) -> None:
    meeting_id = payload["meetingId"]
    suffix = Path(payload.get("filename") or "recording").suffix or ".audio"

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name

        await asyncio.to_thread(
            get_s3_client().download_file,
            payload["storageBucket"],
            payload["storageKey"],
            temp_path,
        )

        transcription = await asyncio.to_thread(transcribe_file, temp_path)
        await publish_transcription_result(
            {
                "meetingId": meeting_id,
                "status": "completed",
                "transcription": transcription,
            }
        )
    except Exception as exc:
        logger.exception("Transcription request failed for meeting %s", meeting_id)
        await publish_transcription_result(
            {
                "meetingId": meeting_id,
                "status": "failed",
                "error": str(exc),
            }
        )
    finally:
        if "temp_path" in locals():
            Path(temp_path).unlink(missing_ok=True)


async def publish_transcription_result(payload: dict[str, Any]) -> None:
    await asyncio.to_thread(
        get_redis_client().lpush,
        TRANSCRIPTION_RESULT_QUEUE,
        json.dumps(payload),
    )
