import asyncio
import base64
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from contextlib import asynccontextmanager
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from rich import json
import edge_tts
import uvicorn
import logging


from app.models import ChatRequest, ChatResponse, TTSRequest

RATE_IMIT_MESSAGE = (

"You've reached your daily API limit for this assistant."
"Your credits Will reset in few hours or you can upgrade your plan for more"
"Please try again later")

def is_rate_limit_error(exc: Exception) -> bool:

    msg = str(exc)
    return "429" in msg or "rate limit" in msg or "tokens per day" in msg

from app.services.vector_store import VectorStoreService
from app.services.groq_service import GroqService
from app.services.realtime_service import RealtimeGroqService
from app.services.chat_service import ChatService
from config import VECTOR_STORE_DIR, TTS_VOICE, TTS_RATE
from langchain_community.vectorstores import FAISS


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("J.A.R.V.I.S")

vector_store_service = None
groq_service = None
realtime_service = None
chat_service = None
brain_service = None

def print_title():
    print("J.A.R.V.I.S - Just A Rather Very Intelligent System")

print_title()
logger.info("Initializing vector store...")
vector_store_service = VectorStoreService()
logger.info("Loading vector store...")
vector_store_service.load_vector_store()
vector_store_service.create_vector_store()
logger.info("Vector store loaded successfully.")

logger.info("Initializing GroqService...")
groq_service = GroqService(vector_store_service)
logger.info("GroqService initialized successfully.")

logger.info("Initializing RealtimeGroqService...")
realtime_service = RealtimeGroqService(groq_service)
logger.info("RealtimeGroqService initialized successfully.")

logger.info("Initializing ChatService...")
chat_service = ChatService(groq_service, realtime_service)
logger.info("ChatService initialized successfully.")

logger.info("J.A.R.V.I.S is ready!")

app = FastAPI(
    title="J.A.R.V.I.S API",
    description="API for J.A.R.V.I.S - Just A Rather Very Intelligent System"
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    )

class TimingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - t0
        path = request.url.path
        logger.info(f"Request to {path} took {elapsed:.2f} seconds")
        return response

app.add_middleware(TimingMiddleware)

@app.get("/api")
async def api_info():
    return {
        "message": "Welcome to J.A.R.V.I.S API",
        "endpoints": {
            "/chat": "General chat endpoint (pure LLM, no web search)",
            "/chat/realtime": "Realtime chat endpoint (with Tavily web search)",
            "/chat/history/{session_id}": "Get chat history",
            "/health": "Health check endpoint",
            "/tts": "Text-to-speech endpoint"
        }
    }



@app.get("/health")
async def health_check():
    try:
        return {"status": "healthy",
                "vector_store": vector_store_service is not None,
                "groq_service": groq_service is not None,
                "realtime_service": realtime_service is not None,
                "chat_service": chat_service is not None
                }
    except Exception as e:
        logger.warning(f"Health check failed: {e}")
        return {"status": "degraded", "error": str(e)}

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    if not chat_service:
        raise HTTPException(status_code=503, detail="Chat service is not available")
    try:
        session_id = chat_service.get_or_create_session(request.session_id)
        response = chat_service.process_message(session_id, request.message)
        chat_service.save_chat_session(session_id)
        return ChatResponse(session_id=session_id, response=response)
    except Exception as e:
       
        if is_rate_limit_error(e):
            logger.warning(f"Rate limit hit: {e}")
            raise HTTPException(status_code=429, detail=RATE_IMIT_MESSAGE)
        raise HTTPException(status_code=500, detail="Error processing chat request: " + str(e))
    
_SPLIT_RE = re.compile(r"(?<=[.!?,;:])\s+")
_MIN_WORDS_FIRST = 2
_MIN_WORDS = 3
_MERGE_IF_WORDS = 2

def _split_sentences(buf:str):
    parts = _SPLIT_RE.split(buf)
    if len(parts) <= 1:
        return [], buf

    raw = [p.strip() for p in parts[:-1] if p.strip()]
    sentences, pending = [], ""

    for s in raw:
        if pending:
            s = (pending + " " + s).strip()
            pending = ""
        min_req = _MIN_WORDS_FIRST if not sentences else _MIN_WORDS
        if len(s.split()) < min_req:
            pending = s
            continue
        sentences.append(s)

    remaining = (pending + " " + parts[-1]).strip() if pending else parts[-1].strip()
    return sentences, remaining

def _merge_short(sentences):
    if not sentences:
        return []
    merged = [sentences[0]]
    for s in sentences[1:]:
        if len(merged[-1].split()) < _MERGE_IF_WORDS:
            merged[-1] += " " + s
        else:
            merged.append(s)
    return merged

def _generate_tts_sync(text:str, voice:str, rate:str) -> bytes:
    async def _inner():
        communicate = edge_tts.Communicate(text, voice=voice, rate=rate)
        parts = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                parts.append(chunk["data"])
        return b"".join(parts)
    return asyncio.run(_inner())

_tts_pool = ThreadPoolExecutor(max_workers=4)

def _stream_generator(session_id: str, chunk_iter, is_realtime:bool, tts_enabled:bool = False):
    yield "data: " + json.dumps({"session_id": session_id, "chunk": "", "done": False}) + "\n\n"
    buffer = ""
    held = None
    is_first = True
    audio_queue = []

    def _submit(text):
        audio_queue.append((_tts_pool.submit(_generate_tts_sync,text,TTS_VOICE,TTS_RATE),text))

    def _drain_ready():
        events = []
        while audio_queue and audio_queue[0][0].done():
            future, text = audio_queue.pop(0)
            try:
                audio_data = future.result()
                b64 = base64.b64encode(audio_data).decode("ascii")
                events.append("data: " + json.dumps({"audio": b64, "sentence": text}) + "\n\n")
            except Exception as e:
                logger.error(f"TTS generation failed for text: {text}, error: {e}")
        return events

    try:
        for chunk in chunk_iter:
            if isinstance(chunk, dict) and "_search_result" in chunk:
                yield "data: " + json.dumps({"search_result": chunk["_search_result"]}) + "\n\n"
                continue
            if not chunk:
                continue

            yield "data: " + json.dumps({"chunk": chunk, "done": False}) + "\n\n"

            if not tts_enabled:
                continue

            for event in _drain_ready():
                yield event

            buffer += chunk
            sentences, buffer = _split_sentences(buffer)
            sentences = _merge_short(sentences)

            if held and sentences and len(sentences[0].split()) <= _MERGE_IF_WORDS:
                held = (held + " " + sentences[0]).strip()
                sentences = sentences[1:]

            for i, s in enumerate(sentences):
                min_w = _MIN_WORDS_FIRST if is_first else _MIN_WORDS

                if len(s.split()) < min_w:
                    continue

                is_last = (i == len(sentences) - 1)

                if held:
                    _submit(held)
                    held = None
                    is_first = False

                if is_last:
                    held = s
                else:
                    _submit(s)
                    is_first = False

    except Exception as e:
        for future, _ in audio_queue:
            future.cancel()
        yield "data: " + json.dumps({"chunk": "", "done": True, "error": str(e)}) + "\n\n"
        return

    if tts_enabled:
        remaining = buffer.strip()

        if held:
            if remaining and len(remaining.split()) <= _MERGE_IF_WORDS:
                _submit((held + " " + remaining).strip())
            else:
                _submit(held)
                if remaining:
                    _submit(remaining)
        elif remaining:
            _submit(remaining)

    for future, sent in audio_queue:
        try:
            audio_data = future.result()
            b64 = base64.b64encode(audio_data).decode("ascii")
            yield "data: " + json.dumps({"audio": b64, "sentence": sent}) + "\n\n"
        except Exception as e:
            logger.error(f"TTS generation failed for text: {sent}, error: {e}")

    yield "data: " + json.dumps({"session_id": session_id, "chunk": "", "done": True}) + "\n\n"

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    if not chat_service:
        raise HTTPException(status_code=503, detail="Chat service is not available")
    
    try:
        session_id = chat_service.get_or_create_session(request.session_id)
        chunk_iter = chat_service.process_realtime_message(session_id, request.message)
        return StreamingResponse(_stream_generator(session_id, chunk_iter, False, request.tts), media_type="text/event-stream",headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    except ValueError as ve:
        logger.warning(f"Invalid request: {ve}")
        raise HTTPException(status_code=400, detail=str(ve))

    except Exception as e:
        if is_rate_limit_error(e):
            logger.warning(f"Rate limit hit: {e}")
            raise HTTPException(status_code=429, detail=RATE_IMIT_MESSAGE)
        raise HTTPException(status_code=500, detail="Error processing chat request: " + str(e))

    
@app.post("/chat/realtime", response_model=ChatResponse)
async def realtime_chat(request: ChatRequest):
    if not chat_service:
        raise HTTPException(status_code=503, detail="Chat service is not initialized")
    if not realtime_service:
        raise HTTPException(status_code=503, detail="Realtime chat service is not initialized")
    try:
        session_id = chat_service.get_or_create_session(request.session_id)
        response = chat_service.process_message_realtime(session_id, request.message)
        chat_service.save_chat_session(session_id)
        return ChatResponse(session_id=session_id, response=response)
    except ValueError as ve:
        logger.warning(f"Invalid request: {ve}")
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        if is_rate_limit_error(e):
            logger.warning(f"Rate limit hit: {e}")
            raise HTTPException(status_code=429, detail=RATE_IMIT_MESSAGE)
        logger.error(f"Error processing realtime chat request: {e}")
        raise HTTPException(status_code=500, detail="Error processing realtime chat request: " + str(e))

@app.post("/chat/realtime/stream")
async def realtime_chat_stream(request: ChatRequest):
    if not chat_service:
        raise HTTPException(status_code=503, detail="Chat service is not initialized")
    if not realtime_service:
        raise HTTPException(status_code=503, detail="Realtime chat service is not initialized")
    try:
        session_id = chat_service.get_or_create_session(request.session_id)
        chunk_iter = chat_service.process_realtime_message_realtime(session_id, request.message)
        return StreamingResponse(_stream_generator(session_id, chunk_iter, True, request.tts), media_type="text/event-stream",headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    except ValueError as ve:
        logger.warning(f"Invalid request: {ve}")
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        if is_rate_limit_error(e):
            logger.warning(f"Rate limit hit: {e}")
            raise HTTPException(status_code=429, detail=RATE_IMIT_MESSAGE)
        logger.error(f"Error processing realtime chat stream request: {e}")
        raise HTTPException(status_code=500, detail="Error processing realtime chat stream request: " + str(e))

@app.post("/chat/jarvis/stream")
async def jarvis_chat_stream(request: ChatRequest):
    if not chat_service:
        raise HTTPException(status_code=503, detail="Chat service is not initialized")
    logger.info(f"Received Jarvis chat stream request: session_id={request.session_id}, message={request.message[:50]}..., tts={request.tts}")
    try:
        session_id = chat_service.get_or_create_session(request.session_id)
        chunk_iter = chat_service.process_jarvis_message_stream(session_id, request.message)
        return StreamingResponse(_stream_generator(session_id, chunk_iter, True, request.tts), media_type="text/event-stream",headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    except ValueError as ve:
        logger.warning(f"Invalid request: {ve}")
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        if is_rate_limit_error(e):
            logger.warning(f"Rate limit hit: {e}")
            raise HTTPException(status_code=429, detail=RATE_IMIT_MESSAGE)
        logger.error(f"Error processing Jarvis chat stream request: {e}")
        raise HTTPException(status_code=500, detail="Error processing Jarvis chat stream request: " + str(e))

@app.get("/chat/history/{session_id}")
async def get_chat_history(session_id: str):
    if not chat_service:
        raise HTTPException(status_code=503, detail="Chat service is not initialized")
    try:
        history = chat_service.get_chat_history(session_id)
        return {"session_id": session_id, "history": [{
            "role": msg.role,
            "content": msg.content
        } for msg in history]}
    except Exception as e:
        logger.error(f"Error retrieving chat history for session {session_id}: {e}")
        raise HTTPException(status_code=500, detail="Error retrieving chat history: " + str(e))
           
        
@app.post("/tts")
async def text_to_speech(request: TTSRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    async def generate():
        try:
            communicate = edge_tts.Communicate(text, voice=TTS_VOICE, rate=TTS_RATE)
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    yield chunk["data"]
        except Exception as e:
            logger.error(f"TTS generation failed for text: {text}, error: {e}")
    
    return StreamingResponse(generate(), media_type="audio/mpeg", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    

_frontend_dir = Path(__file__).resolve().parent.parent / "frontend"

if _frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(_frontend_dir),html=True), name="frontend")
    app.add_api_route("/", lambda: RedirectResponse(url="/app"))


def run():
  uvicorn.run(
      "app.main:app",
      host="0.0.0.0",
      port=8000,
      reload=False,
      log_level="info"
    ) 
            
if __name__ == "__main__":    
    run()
