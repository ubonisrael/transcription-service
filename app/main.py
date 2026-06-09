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
from google import genai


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
    get_gemini_client()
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
def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    log_flow("gemini.client.ready", model=os.getenv("GEMINI_TRANSCRIPTION_MODEL", "gemini-3.5-flash"))
    return genai.Client(api_key=api_key)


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
      result = transcribe_file(temp_path, meeting_id=None, mime_type=file.content_type)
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


def transcribe_file(file_path: str, meeting_id: str | None, mime_type: str | None) -> dict:
    started_at = time.perf_counter()
    model = os.getenv("GEMINI_TRANSCRIPTION_MODEL", "gemini-3.5-flash")
    log_flow(
        "gemini.transcription.started",
        meetingId=meeting_id,
        filePath=file_path,
        mimeType=mime_type,
        model=model,
    )
    uploaded_file = upload_gemini_file(file_path, meeting_id, mime_type)
    try:
        response = get_gemini_client().models.generate_content(
            model=model,
            contents=[transcription_prompt(), uploaded_file],
        )
        parsed = parse_transcription_response(response.text or "")
    finally:
        delete_gemini_file(uploaded_file)

    log_flow(
        "gemini.transcription.completed",
        meetingId=meeting_id,
        language=parsed["language"],
        transcriptCharacters=len(parsed["text"]),
        segmentCount=len(parsed["segments"]),
        elapsedSeconds=round(time.perf_counter() - started_at, 2),
    )

    return parsed


def upload_gemini_file(file_path: str, meeting_id: str | None, mime_type: str | None):
    started_at = time.perf_counter()
    file_size = Path(file_path).stat().st_size
    log_flow(
        "gemini.file_upload.started",
        meetingId=meeting_id,
        filePath=file_path,
        mimeType=mime_type,
        fileBytes=file_size,
    )
    uploaded_file = get_gemini_client().files.upload(file=file_path)
    log_flow(
        "gemini.file_upload.completed",
        meetingId=meeting_id,
        fileUri=getattr(uploaded_file, "uri", None),
        fileName=getattr(uploaded_file, "name", None),
        elapsedSeconds=round(time.perf_counter() - started_at, 2),
    )
    return uploaded_file


def delete_gemini_file(uploaded_file: Any) -> None:
    file_name = getattr(uploaded_file, "name", None)
    if not file_name:
        return
    try:
        get_gemini_client().files.delete(name=file_name)
        log_flow("gemini.file_deleted", fileName=file_name)
    except Exception as exc:
        log_flow_error("gemini.file_delete.failed", fileName=file_name, error=str(exc))


def transcription_prompt() -> str:
    return """
Generate a detailed transcript of this meeting recording.

Return only valid JSON with this exact shape:
{
  "language": "primary BCP-47 language code, such as en",
  "segments": [
    {
      "start": 0.0,
      "end": 12.4,
      "text": "spoken words for this segment"
    }
  ]
}

Use seconds from the beginning of the recording for start and end.
If exact timestamps are uncertain, provide your best approximate timestamps.
Do not include markdown fences or explanatory text.
""".strip()


def parse_transcription_response(response_text: str) -> dict:
    payload = extract_json(response_text)
    segments = [
        normalize_segment(segment)
        for segment in payload.get("segments", [])
        if str(segment.get("text", "")).strip()
    ]
    if not segments and response_text.strip():
        segments = [{"start": 0.0, "end": 0.0, "text": response_text.strip()}]

    text = " ".join(segment["text"] for segment in segments)
    return {
        "text": text,
        "segments": segments,
        "language": payload.get("language") or "unknown",
    }


def extract_json(response_text: str) -> dict[str, Any]:
    cleaned = response_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        cleaned = cleaned.removesuffix("```").strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {"language": "unknown", "segments": [{"start": 0.0, "end": 0.0, "text": response_text}]}
        return json.loads(cleaned[start : end + 1])


def normalize_segment(segment: dict[str, Any]) -> dict[str, Any]:
    return {
        "start": parse_seconds(segment.get("start", segment.get("start_seconds", 0.0))),
        "end": parse_seconds(segment.get("end", segment.get("end_seconds", 0.0))),
        "text": str(segment.get("text", "")).strip(),
    }


def parse_seconds(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)

    value_text = str(value).strip()
    if ":" not in value_text:
        try:
            return float(value_text)
        except ValueError:
            return 0.0

    parts = [float(part) for part in value_text.split(":")]
    total = 0.0
    for part in parts:
        total = total * 60 + part
    return total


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

        transcription = await asyncio.to_thread(
            transcribe_file,
            temp_path,
            meeting_id,
            payload.get("mimeType"),
        )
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
