import asyncio
import json
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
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


def log_flow(event: str, **details: Any) -> None:
    logger.info(
        json.dumps(
            {
                "service": "transcription-service",
                "event": event,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **details,
            }
        )
    )


def log_flow_error(event: str, **details: Any) -> None:
    logger.error(
        json.dumps(
            {
                "service": "transcription-service",
                "event": event,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **details,
            }
        )
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(get_model)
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
    started_at = time.perf_counter()
    log_flow(
        "transcription.model.loading",
        modelSize=model_size,
        device=device,
        computeType=compute_type,
        cacheDir=os.getenv("HF_HOME") or os.getenv("HUGGINGFACE_HUB_CACHE") or "/root/.cache/huggingface",
        hfHubDisableXet=os.getenv("HF_HUB_DISABLE_XET"),
    )
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    log_flow(
        "transcription.model.loaded",
        modelSize=model_size,
        device=device,
        computeType=compute_type,
        elapsedSeconds=round(time.perf_counter() - started_at, 2),
    )
    return model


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
      log_flow(
          "http.transcribe.received",
          filename=file.filename,
          contentType=file.content_type,
      )
      with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
          temp_path = temp_file.name
          bytes_written = 0
          while chunk := await file.read(1024 * 1024):
              temp_file.write(chunk)
              bytes_written += len(chunk)

      log_flow(
          "http.transcribe.file_buffered",
          filename=file.filename,
          bytesWritten=bytes_written,
      )
      result = transcribe_file(temp_path, meeting_id=None)
      log_flow(
          "http.transcribe.completed",
          filename=file.filename,
          transcriptCharacters=len(result["text"]),
          segmentCount=len(result["segments"]),
      )
      return result
    except Exception as exc:
      log_flow_error(
          "http.transcribe.failed",
          filename=file.filename,
          error=str(exc),
      )
      raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
      if "temp_path" in locals():
          Path(temp_path).unlink(missing_ok=True)


def transcribe_file(file_path: str, meeting_id: str | None) -> dict:
    started_at = time.perf_counter()
    log_flow(
        "transcription.model.started",
        meetingId=meeting_id,
        filePath=file_path,
    )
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

    log_flow(
        "transcription.model.completed",
        meetingId=meeting_id,
        language=info.language,
        transcriptCharacters=len(text),
        segmentCount=len(normalized_segments),
        elapsedSeconds=round(time.perf_counter() - started_at, 2),
    )

    return {
        "text": text,
        "segments": normalized_segments,
        "language": info.language,
    }


async def queue_consumer_loop() -> None:
    log_flow("redis.transcription_request.listener_started", queue=TRANSCRIPTION_REQUEST_QUEUE)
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
            log_flow(
                "redis.transcription_request.received",
                meetingId=payload.get("meetingId"),
                queue=TRANSCRIPTION_REQUEST_QUEUE,
                storageBucket=payload.get("storageBucket"),
                storageKey=payload.get("storageKey"),
                filename=payload.get("filename"),
                mimeType=payload.get("mimeType"),
            )
            await process_transcription_request(payload)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Failed while consuming transcription request")
            log_flow_error(
                "redis.transcription_request.consumer_failed",
                error=str(exc),
            )
            await asyncio.sleep(2)


async def process_transcription_request(payload: dict[str, Any]) -> None:
    meeting_id = payload["meetingId"]
    suffix = Path(payload.get("filename") or "recording").suffix or ".audio"

    try:
        log_flow(
            "storage.download.started",
            meetingId=meeting_id,
            storageBucket=payload["storageBucket"],
            storageKey=payload["storageKey"],
            filename=payload.get("filename"),
        )
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name

        await asyncio.to_thread(
            get_s3_client().download_file,
            payload["storageBucket"],
            payload["storageKey"],
            temp_path,
        )

        file_size = Path(temp_path).stat().st_size
        log_flow(
            "storage.download.completed",
            meetingId=meeting_id,
            storageBucket=payload["storageBucket"],
            storageKey=payload["storageKey"],
            localFileBytes=file_size,
        )

        transcription = await asyncio.to_thread(transcribe_file, temp_path, meeting_id)
        await publish_transcription_result(
            {
                "meetingId": meeting_id,
                "status": "completed",
                "transcription": transcription,
            }
        )
        log_flow(
            "redis.transcription_result.published",
            meetingId=meeting_id,
            queue=TRANSCRIPTION_RESULT_QUEUE,
            status="completed",
            transcriptCharacters=len(transcription["text"]),
            segmentCount=len(transcription["segments"]),
        )
    except Exception as exc:
        logger.exception("Transcription request failed for meeting %s", meeting_id)
        log_flow_error(
            "transcription.request.failed",
            meetingId=meeting_id,
            error=str(exc),
        )
        await publish_transcription_result(
            {
                "meetingId": meeting_id,
                "status": "failed",
                "error": str(exc),
            }
        )
        log_flow(
            "redis.transcription_result.published",
            meetingId=meeting_id,
            queue=TRANSCRIPTION_RESULT_QUEUE,
            status="failed",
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
