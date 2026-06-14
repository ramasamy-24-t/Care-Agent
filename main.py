"""
main.py

FarAway — AI Multi-Agent Customer Support System
FastAPI application entry point.

Endpoints
---------
GET  /          Health check — confirms the application is running.
POST /chat      Primary chat endpoint — receives a user message, routes it
                through the orchestrator, and returns the agent's response.

Run with:
    uvicorn main:app --reload
"""

import logging
import sys
from contextlib import asynccontextmanager
import base64
import json
import asyncio
import os

from fastapi import FastAPI, HTTPException, Request, Form, Response, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from twilio.twiml.messaging_response import MessagingResponse
from starlette.websockets import WebSocketDisconnect

from deepgram import DeepgramClient
from deepgram.core.events import EventType

from agents.orchestrator import OrchestratorAgent
from services.translation import TranslationService

# ---------------------------------------------------------------------------
# Logging configuration
# Set up structured, levelled logging for the whole application.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("faraway")


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    """Incoming payload for the /chat endpoint."""
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The customer's message or question.",
        examples=["Book a service visit for tomorrow morning"],
    )


class HealthResponse(BaseModel):
    """Response schema for the root health-check endpoint."""
    application: str
    status: str
    version: str


class AgentResult(BaseModel):
    """Nested result returned by any agent."""
    success: bool
    action: str
    message: str

    class Config:
        extra = "allow"   # Allow additional fields from individual agents


class ChatResponse(BaseModel):
    """Response schema for the /chat endpoint."""
    agent: str = Field(..., description="Name of the agent that handled the request.")
    result: AgentResult = Field(..., description="The agent's structured response.")

    class Config:
        extra = "allow"


# ---------------------------------------------------------------------------
# Application lifespan — initialise shared resources once at startup
# ---------------------------------------------------------------------------

# Shared orchestrator instance — created once and reused across all requests
_orchestrator: OrchestratorAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle manager."""
    global _orchestrator

    logger.info("FarAway is starting up …")
    try:
        _orchestrator = OrchestratorAgent()
        logger.info("OrchestratorAgent ready.")
    except Exception as exc:
        logger.critical("Failed to initialise OrchestratorAgent: %s", exc)
        # We still allow the server to start so health checks can respond,
        # but /chat will return 503 until the orchestrator is available.

    yield  # Application is running

    logger.info("FarAway is shutting down.")
    _orchestrator = None


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="FarAway Customer Support API",
    description=(
        "AI-powered multi-agent customer support system for consumer electronics "
        "and home appliances. Routes messages to specialist agents via an "
        "LLM-based orchestrator."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS middleware — allow all origins for now (lock down in production)
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global exception handler — catch any unhandled exceptions and return 500
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "Unhandled exception on %s %s: %s",
        request.method,
        request.url.path,
        exc,
        exc_info=True,
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "detail": "An unexpected error occurred. Please try again later.",
        },
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get(
    "/",
    response_model=HealthResponse,
    summary="Health Check",
    tags=["System"],
)
async def root() -> HealthResponse:
    """
    Returns the application name, status, and version.

    Use this endpoint to verify that the FarAway API is up and running.
    """
    logger.info("Health check requested.")
    return HealthResponse(
        application="FarAway",
        status="running",
        version="1.0.0",
    )


@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="Send a message to the customer support system",
    tags=["Chat"],
)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Main chat endpoint.

    Workflow:
    1. Receive the customer message.
    2. Pass it to the OrchestratorAgent for intent classification.
    3. Orchestrator routes the message to the appropriate specialist agent.
    4. Return the agent's structured response.

    Possible agents: **onboarding**, **booking**, **rag**
    """
    logger.info("POST /chat — incoming message: %r", request.message)

    if _orchestrator is None:
        logger.error("OrchestratorAgent is not available.")
        raise HTTPException(
            status_code=503,
            detail=(
                "The support system is temporarily unavailable. "
                "Please try again in a moment."
            ),
        )

    try:
        response = _orchestrator.route_message(request.message)
        logger.info(
            "POST /chat — responded with agent=%r, success=%s",
            response.get("agent"),
            response.get("result", {}).get("success"),
        )
        return ChatResponse(**response)

    except HTTPException:
        raise  # Re-raise FastAPI HTTP exceptions as-is

    except Exception as exc:
        logger.error("Error in /chat endpoint: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your message. Please try again.",
        )


def format_for_whatsapp(text: str) -> str:
    import re
    # Clean up non-standard Unicode characters that can break carrier delivery
    text = text.replace("\u202f", " ")  # Narrow no-break space -> normal space
    text = text.replace("\u200b", "")   # Zero-width space -> empty
    text = text.replace("\u2011", "-")  # Non-breaking hyphen -> standard hyphen
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"') # Curly to straight quotes
    
    # 1. Convert bold markdown **bold** to *bold* (WhatsApp style)
    text = re.sub(r"\*\*(.*?)\*\*", r"*\1*", text)
    
    # 2. Convert standard headers like ### Header to *Header*
    text = re.sub(r"^###?\s+(.*?)$", r"*\1*", text, flags=re.MULTILINE)
    
    # 3. Clean up list dashes to bullet points
    text = re.sub(r"^[-*]\s+\*(.*?)\*:", r"• *\1*:", text, flags=re.MULTILINE)
    text = re.sub(r"^[-*]\s+", r"• ", text, flags=re.MULTILINE)
    
    # 4. Remove excessive double empty lines, limit to max 2 newlines
    text = re.sub(r"\n{3,}", r"\n\n", text)
    
    return text


@app.post(
    "/whatsapp",
    summary="Webhook for Twilio WhatsApp integration",
    tags=["Chat"],
)
async def whatsapp_webhook(request: Request) -> Response:
    """
    Receives incoming WhatsApp messages from Twilio.
    Supports text, voice notes (auto-transcribed via Deepgram), and images (gracefully handles vision model support).
    Routes them to the OrchestratorAgent, and returns the response in TwiML format.
    """
    logger.info("POST /whatsapp — incoming request")

    if _orchestrator is None:
        logger.error("OrchestratorAgent is not available.")
        twiml_init = MessagingResponse()
        twiml_init.message("The support system is temporarily unavailable. Please try again in a moment.")
        return Response(content=str(twiml_init), media_type="application/xml")

    try:
        form_data = await request.form()
        sender = form_data.get("From", "")
        if sender:
            from vector_extraction.db import normalize_phone_number
            sender = normalize_phone_number(sender)
        body = form_data.get("Body", "")
        num_media = int(form_data.get("NumMedia", "0") or 0)
        
        logger.info("WhatsApp payload — From: %s, Body: %r, NumMedia: %d", sender, body, num_media)

        transcripts = []
        image_descriptions = []
        unsupported_media = False

        # Process media attachments
        for i in range(num_media):
            media_url = form_data.get(f"MediaUrl{i}")
            media_type = form_data.get(f"MediaContentType{i}", "")
            
            logger.info("Processing media %d — URL: %s, Type: %s", i, media_url, media_type)

            if not media_url:
                continue

            if media_type.startswith("audio/"):
                # Transcribe the audio URL using Deepgram
                try:
                    import httpx
                    
                    account_sid = os.getenv("account_sid") or os.getenv("TWILIO_ACCOUNT_SID")
                    auth_token = os.getenv("auth_token") or os.getenv("TWILIO_AUTH_TOKEN")
                    auth = (account_sid, auth_token) if account_sid and auth_token else None
                    
                    logger.info("Downloading WhatsApp voice note (auth enabled: %s)...", bool(auth))
                    async with httpx.AsyncClient() as httpx_client:
                        # Follow redirects since Twilio URLs redirect to signed S3 URLs
                        response = await httpx_client.get(media_url, auth=auth, follow_redirects=True)
                        response.raise_for_status()
                        audio_bytes = response.content
                    
                    logger.info("Downloaded %d bytes of audio. Transcribing via Deepgram...", len(audio_bytes))
                    
                    dg_client = DeepgramClient(api_key=os.getenv("DEEPGRAM_API_KEY"))
                    # Call transcribe_file synchronously in a thread
                    def transcribe():
                        response = dg_client.listen.v1.media.transcribe_file(
                            request=audio_bytes,
                            model="nova-2",
                            smart_format=True
                        )
                        return response.results.channels[0].alternatives[0].transcript
                    
                    transcript = await asyncio.to_thread(transcribe)
                    if transcript.strip():
                        logger.info("Transcribed voice note: %r", transcript)
                        transcripts.append(transcript)
                except Exception as exc:
                    logger.error("Failed to transcribe WhatsApp voice note: %s", exc)
                    unsupported_media = True

            elif media_type.startswith("image/"):
                # Try to describe the image using Azure OpenAI (requires a model that supports vision)
                try:
                    llm_service = _orchestrator.llm
                    prompt = [
                        {"type": "text", "text": "Describe this image in detail focusing on any product damage, appliance issue, or context for customer support. Be very concise (under 50 words)."},
                        {"type": "image_url", "image_url": {"url": media_url}}
                    ]
                    # Call LLM in thread since it's synchronous
                    def describe_image():
                        return llm_service.chat_completion(
                            prompt=prompt,
                            system_prompt="You are a customer support assistant describing images sent by users.",
                            max_tokens=150
                        )
                    description = await asyncio.to_thread(describe_image)
                    logger.info("Image description generated: %r", description)
                    image_descriptions.append(f"[Image sent by customer: {description}]")
                except Exception as exc:
                    # If model doesn't support vision, we get a 400 error (unsupported content type)
                    logger.warning("Multimodal vision request failed: %s. Model likely does not support vision.", exc)
                    unsupported_media = True
            else:
                logger.warning("Unsupported media type: %s", media_type)
                unsupported_media = True

        # Combine inputs: User's typed text + transcripts + image descriptions
        combined_inputs = []
        if body.strip():
            combined_inputs.append(body.strip())
        if transcripts:
            combined_inputs.extend(transcripts)
        if image_descriptions:
            combined_inputs.extend(image_descriptions)

        final_user_message = " ".join(combined_inputs).strip()

        # Handle empty message
        if not final_user_message:
            twiml_response = MessagingResponse()
            if unsupported_media:
                twiml_response.message(
                    "I received your attachment, but I couldn't process this format. "
                    "If it was an image or voice note, my current AI model may not support it or the format is incorrect. "
                    "Please try describing the issue in text or sending a standard message."
                )
            else:
                twiml_response.message("Hello! How can I help you today?")
            return Response(content=str(twiml_response), media_type="application/xml")

        # Route the final message to OrchestratorAgent
        response = await asyncio.to_thread(
            _orchestrator.route_message,
            final_user_message,
            phone_number=sender
        )
        reply_text = response.get("result", {}).get("message", "I'm sorry, I couldn't process that.")
        reply_text = format_for_whatsapp(reply_text)

        # If we failed to describe some media, append a gentle notice
        if unsupported_media and not image_descriptions and not transcripts:
            reply_text += (
                "\n\n*(Note: I noticed you sent an attachment. My current system does not support "
                "direct image or voice analysis. Please describe the issue in text!)*"
            )

    except Exception as exc:
        logger.error("Error in /whatsapp webhook: %s", exc, exc_info=True)
        reply_text = "An error occurred while processing your request. Please try again."

    twiml_response = MessagingResponse()
    twiml_response.message(reply_text)
    return Response(content=str(twiml_response), media_type="application/xml")


# ---------------------------------------------------------------------------
# VoIP Voice Agent Bridge Configurations & Route
# ---------------------------------------------------------------------------

LANG_MAP = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "es": "Spanish",
}

STT_LANG_MAP = {
    "en": "en-US",
    "hi": "hi-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "ml": "ml-IN",
    "es": "es",
}

TTS_VOICE_MAP = {
    "en": "aura-2-asteria-en",
    "hi": "aura-2-asteria-en",  # falls back to Romanized output on English TTS
    "ta": "aura-2-asteria-en",  # falls back to Romanized output on English TTS
    "te": "aura-2-asteria-en",  # falls back to Romanized output on English TTS
    "ml": "aura-2-asteria-en",  # falls back to Romanized output on English TTS
    "es": "aura-2-diana-es",
}

FILLERS = {
    "en": "One moment, please.",
    "hi": "Ek second rukiyega, main check karta hoon.",
    "ta": "Oru nimidam, irunga check panren.",
    "te": "Oka nimisham, check chestanu.",
    "ml": "Oru nimisham, njan nokkattay.",
    "es": "Un momento, por favor."
}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, lang: str = "select"):
    """
    WebSocket endpoint for Exotel VoIP call integration.
    Supports a dynamic voice-activated language selector at start.
    """
    await websocket.accept()
    logger.info("Voice connection accepted. Query lang parameter=%s", lang)

    # Initialize translation service and deepgram client
    translation_service = TranslationService()
    dg_client = DeepgramClient(api_key=os.getenv("DEEPGRAM_API_KEY"))

    lang_key = lang.lower().strip()
    in_selection_mode = (lang_key == "select")
    current_lang = "en" if in_selection_mode else lang_key

    from vector_extraction.db import normalize_phone_number
    query_phone = (
        websocket.query_params.get("phone_number")
        or websocket.query_params.get("From")
        or websocket.query_params.get("from")
        or websocket.query_params.get("caller_id")
        or websocket.query_params.get("callerId")
    )
    caller_phone = normalize_phone_number(query_phone) if query_phone else None
    if caller_phone:
        logger.info("Voice connection accepted. Query phone parameter=%s", caller_phone)

    transcript_queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    stream_sid = None
    accumulated_transcript = []

    # Active Deepgram connection handles
    active_conn = None
    active_sock = None

    cached_filler_payloads = []

    # Pregenerate filler audio chunks to stream them instantly
    async def pregenerate_filler(lang_code):
        nonlocal cached_filler_payloads
        cached_filler_payloads = []
        filler_text = FILLERS.get(lang_code, "One moment, please.")
        tts_voice = TTS_VOICE_MAP.get(lang_code, "aura-2-asteria-en")
        try:
            logger.info("Pre-generating filler TTS: %r using voice %s", filler_text, tts_voice)
            audio_stream = await asyncio.to_thread(
                dg_client.speak.v1.audio.generate,
                text=filler_text,
                model=tts_voice,
                encoding="linear16",
                sample_rate=8000,
                container="none"
            )
            buffer = bytearray()
            chunk_size = 3200
            for chunk in audio_stream:
                buffer.extend(chunk)
                while len(buffer) >= chunk_size:
                    send_chunk = bytes(buffer[:chunk_size])
                    del buffer[:chunk_size]
                    payload = base64.b64encode(send_chunk).decode()
                    cached_filler_payloads.append(payload)
            if len(buffer) > 0:
                if len(buffer) < chunk_size:
                    padding_len = chunk_size - len(buffer)
                    buffer.extend(b'\x00' * padding_len)
                else:
                    remainder = len(buffer) % 320
                    if remainder != 0:
                        padding_len = 320 - remainder
                        buffer.extend(b'\x00' * padding_len)
                while len(buffer) >= chunk_size:
                    send_chunk = bytes(buffer[:chunk_size])
                    del buffer[:chunk_size]
                    payload = base64.b64encode(send_chunk).decode()
                    cached_filler_payloads.append(payload)
                if len(buffer) > 0:
                    send_chunk = bytes(buffer)
                    payload = base64.b64encode(send_chunk).decode()
                    cached_filler_payloads.append(payload)
            logger.info("Successfully pre-generated filler TTS (%d chunks).", len(cached_filler_payloads))
        except Exception as e:
            logger.error("Failed to pre-generate filler: %s", e)

    def on_message(self_or_result, result=None, *args, **kwargs):
        obj = result if result is not None else self_or_result
        try:
            if isinstance(obj, dict):
                is_final = obj.get("is_final", False)
                speech_final = obj.get("speech_final", False)
                channel = obj.get("channel", {})
                alternatives = channel.get("alternatives", [{}])
                transcript = alternatives[0].get("transcript", "") if alternatives else ""
            else:
                is_final = getattr(obj, "is_final", False)
                speech_final = getattr(obj, "speech_final", False)
                channel = getattr(obj, "channel", None)
                transcript = ""
                if channel:
                    alternatives = getattr(channel, "alternatives", [])
                    if alternatives:
                        transcript = getattr(alternatives[0], "transcript", "")

            transcript = transcript.strip()
            if transcript and is_final:
                accumulated_transcript.append(transcript)
                
            # If speech is finalized (pause detected), queue the full transcript for processing
            if speech_final:
                full_text = " ".join(accumulated_transcript).strip()
                if full_text:
                    logger.info("Deepgram STT (Speech Finalized): %r", full_text)
                    asyncio.run_coroutine_threadsafe(
                        transcript_queue.put(full_text),
                        loop
                    )
                accumulated_transcript.clear()
        except Exception as exc:
            logger.error("Error parsing Deepgram message: %s", exc)

    def on_error(error, *args, **kwargs):
        logger.error("Deepgram live STT error: %s", error)

    # Function to dynamically connect/switch Deepgram STT languages
    async def start_deepgram(lang_code):
        nonlocal active_conn, active_sock
        
        # Safely disconnect existing connection if open
        if active_conn:
            try:
                await asyncio.to_thread(active_conn.__exit__, None, None, None)
                logger.info("Closed previous Deepgram connection.")
            except Exception as e:
                logger.error("Error closing previous connection: %s", e)
                
        # Open new connection
        stt_lang = STT_LANG_MAP.get(lang_code, "en-US")
        logger.info("Connecting to Deepgram STT for language: %s (%s)", lang_code, stt_lang)
        
        def connect_to_dg():
            conn = dg_client.listen.v1.connect(
                model="nova-3",
                language=stt_lang,
                encoding="linear16",
                sample_rate=8000,
                interim_results=False,
                smart_format=True,
                endpointing=500
            )
            sock = conn.__enter__()
            return conn, sock

        try:
            active_conn, active_sock = await asyncio.to_thread(connect_to_dg)
            active_sock.on(EventType.MESSAGE, on_message)
            active_sock.on(EventType.ERROR, on_error)
            await asyncio.to_thread(active_sock.start_listening)
            logger.info("Deepgram STT started successfully for %s.", lang_code)
        except Exception as e:
            logger.error("Failed to connect/start Deepgram STT: %s", e)

    # Helper function to generate and stream TTS audio
    async def play_tts(text_to_speak: str, voice_model: str):
        try:
            logger.info("Generating TTS audio via Deepgram: %r using voice %s", text_to_speak, voice_model)
            audio_stream = await asyncio.to_thread(
                dg_client.speak.v1.audio.generate,
                text=text_to_speak,
                model=voice_model,
                encoding="linear16",
                sample_rate=8000,
                container="none"
            )
            
            if not stream_sid:
                logger.warning("Attempted to play TTS, but stream_sid is not established yet.")
            
            buffer = bytearray()
            # Recommended chunk size is 3200 bytes (100ms) which is a multiple of 320.
            chunk_size = 3200
            
            for chunk in audio_stream:
                buffer.extend(chunk)
                while len(buffer) >= chunk_size:
                    send_chunk = bytes(buffer[:chunk_size])
                    del buffer[:chunk_size]
                    if stream_sid:
                        payload = base64.b64encode(send_chunk).decode()
                        await websocket.send_text(json.dumps({
                            "event": "media",
                            "stream_sid": stream_sid,
                            "streamSid": stream_sid,
                            "media": {
                                "payload": payload
                            }
                        }))
            
            # Flush remaining buffer with appropriate padding
            if len(buffer) > 0:
                if len(buffer) < chunk_size:
                    # Pad to standard chunk size to avoid short chunks at the end
                    padding_len = chunk_size - len(buffer)
                    buffer.extend(b'\x00' * padding_len)
                else:
                    remainder = len(buffer) % 320
                    if remainder != 0:
                        padding_len = 320 - remainder
                        buffer.extend(b'\x00' * padding_len)
                
                while len(buffer) >= chunk_size:
                    send_chunk = bytes(buffer[:chunk_size])
                    del buffer[:chunk_size]
                    if stream_sid:
                        payload = base64.b64encode(send_chunk).decode()
                        await websocket.send_text(json.dumps({
                            "event": "media",
                            "stream_sid": stream_sid,
                            "streamSid": stream_sid,
                            "media": {
                                "payload": payload
                            }
                        }))
                
                if len(buffer) > 0 and stream_sid:
                    send_chunk = bytes(buffer)
                    payload = base64.b64encode(send_chunk).decode()
                    await websocket.send_text(json.dumps({
                        "event": "media",
                        "stream_sid": stream_sid,
                        "streamSid": stream_sid,
                        "media": {
                            "payload": payload
                        }
                    }))
        except Exception as exc:
            logger.error("Error generating/streaming TTS: %s", exc)

    # Process transcripts task
    async def process_transcripts():
        nonlocal stream_sid, current_lang, in_selection_mode
        while True:
            try:
                transcript = await transcript_queue.get()
                if not transcript or not transcript.strip():
                    continue

                logger.info("Processing voice input transcript: %r (selection_mode: %s)", transcript, in_selection_mode)

                # State 1: Language selection mode
                if in_selection_mode:
                    text_lower = transcript.lower()
                    detected = None
                    
                    if "hind" in text_lower or "हिंदी" in text_lower:
                        detected = "hi"
                    elif "tamil" in text_lower or "தமிழ்" in text_lower:
                        detected = "ta"
                    elif "telug" in text_lower or "తెలుగు" in text_lower:
                        detected = "te"
                    elif "malay" in text_lower or "മലയാളം" in text_lower:
                        detected = "ml"
                    elif "span" in text_lower or "español" in text_lower:
                        detected = "es"
                    elif "engl" in text_lower:
                        detected = "en"
                        
                    if detected:
                        logger.info("Language detected and matched: %s", detected)
                        current_lang = detected
                        in_selection_mode = False
                        
                        lang_name = LANG_MAP.get(detected, "English")
                        tts_voice = TTS_VOICE_MAP.get(detected, "aura-2-asteria-en")
                        
                        # Translate selection confirmation
                        confirmation_en = f"You have selected {lang_name}. How can I help you today?"
                        confirmation_lang = translation_service.translate(
                            confirmation_en,
                            source_language="English",
                            target_language=lang_name
                        )
                        
                        # Pre-generate filler for the new language in the background
                        asyncio.create_task(pregenerate_filler(detected))
                        
                        await play_tts(confirmation_lang, tts_voice)
                        
                        # Reconnect STT to the chosen language if it's not English (English is already running)
                        if detected != "en":
                            await start_deepgram(detected)
                    else:
                        re_prompt = "I didn't quite catch that. Please say English, Hindi, Tamil, Telugu, or Malayalam."
                        await play_tts(re_prompt, "aura-2-asteria-en")
                    continue

                # State 2: Normal conversation flow
                source_lang_name = LANG_MAP.get(current_lang, "English")
                tts_voice = TTS_VOICE_MAP.get(current_lang, "aura-2-asteria-en")

                # Instantly play cached filler audio
                if stream_sid and cached_filler_payloads:
                    logger.info("Playing cached filler audio...")
                    for payload in cached_filler_payloads:
                        await websocket.send_text(json.dumps({
                            "event": "media",
                            "stream_sid": stream_sid,
                            "streamSid": stream_sid,
                            "media": {
                                "payload": payload
                            }
                        }))

                # Translate non-English input text to English
                english_text = transcript
                if source_lang_name != "English":
                    english_text = translation_service.translate(
                        transcript,
                        source_language=source_lang_name,
                        target_language="English"
                    )

                # Route the English text to OrchestratorAgent (prefer caller_phone, fallback to stream_sid)
                session_key = caller_phone if caller_phone else stream_sid
                if _orchestrator is None:
                    english_response = "I am sorry, the system is temporarily unavailable."
                else:
                    response_data = await asyncio.to_thread(
                        _orchestrator.route_message,
                        english_text,
                        phone_number=session_key,
                        channel="voice"
                    )
                    english_response = response_data.get("result", {}).get("message", "")

                # Translate response back to user's selected language
                caller_response = english_response
                if source_lang_name != "English":
                    caller_response = translation_service.translate(
                        english_response,
                        source_language="English",
                        target_language=source_lang_name
                    )

                await play_tts(caller_response, tts_voice)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("Error in transcript processing loop: %s", exc)

    # Keepalive loop for Deepgram STT to avoid 10-second silence timeouts
    async def keep_alive_deepgram():
        while True:
            try:
                await asyncio.sleep(4)  # Send KeepAlive every 4 seconds
                if active_sock:
                    await asyncio.to_thread(active_sock.send_keep_alive)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("Failed to send Deepgram keep-alive: %s", e)

    # Start the background tasks
    process_task = asyncio.create_task(process_transcripts())
    keepalive_task = asyncio.create_task(keep_alive_deepgram())
    stt_task = asyncio.create_task(start_deepgram(current_lang))
    filler_pregen_task = asyncio.create_task(pregenerate_filler(current_lang))

    try:

        while True:
            msg = await websocket.receive_text()
            data = json.loads(msg)
            event = data.get("event")

            if event == "start":
                start_data = data.get("start", {})
                stream_sid = (
                    data.get("stream_sid")
                    or data.get("streamSid")
                    or start_data.get("stream_sid")
                    or start_data.get("streamSid")
                )
                logger.info("Exotel stream started: %s", stream_sid)
                
                # Check for caller number in start event metadata
                event_phone = (
                    start_data.get("from")
                    or start_data.get("From")
                    or start_data.get("caller_id")
                    or start_data.get("callerId")
                )
                custom_params = start_data.get("customParameters")
                if isinstance(custom_params, dict):
                    event_phone = event_phone or custom_params.get("From") or custom_params.get("from") or custom_params.get("phone_number")
                elif isinstance(custom_params, str):
                    from urllib.parse import parse_qs
                    parsed = parse_qs(custom_params)
                    if "From" in parsed:
                        event_phone = event_phone or parsed["From"][0]
                    elif "from" in parsed:
                        event_phone = event_phone or parsed["from"][0]
                    elif "phone_number" in parsed:
                        event_phone = event_phone or parsed["phone_number"][0]
                
                if event_phone:
                    caller_phone = normalize_phone_number(event_phone)
                    logger.info("Extracted caller phone number from start event: %s", caller_phone)
                
                # Greet user based on connection parameters
                if in_selection_mode:
                    greeting = "Welcome to NovaTech Support. Please say your preferred language, like English, Hindi, Tamil, Telugu, or Malayalam."
                    await play_tts(greeting, "aura-2-asteria-en")
                else:
                    greeting_en = "Welcome to NovaTech Support. How can I help you today?"
                    lang_name = LANG_MAP.get(current_lang, "English")
                    tts_voice = TTS_VOICE_MAP.get(current_lang, "aura-2-asteria-en")
                    
                    greeting_lang = greeting_en
                    if lang_name != "English":
                        greeting_lang = translation_service.translate(
                            greeting_en,
                            source_language="English",
                            target_language=lang_name
                        )
                    await play_tts(greeting_lang, tts_voice)
                    
            elif event == "media":
                payload = data["media"]["payload"]
                audio_chunk = base64.b64decode(payload)
                if active_sock:
                    await asyncio.to_thread(active_sock.send_media, audio_chunk)
                    
            elif event == "stop":
                logger.info("Exotel stream stopped: %s", stream_sid)
                break
    except WebSocketDisconnect:
        logger.info("Exotel client disconnected.")
    except Exception as e:
        logger.error("Error in Exotel voice handler: %s", e)
    finally:
        process_task.cancel()
        keepalive_task.cancel()
        stt_task.cancel()
        filler_pregen_task.cancel()
        try:
            await asyncio.gather(process_task, keepalive_task, stt_task, filler_pregen_task, return_exceptions=True)
        except Exception:
            pass
            
        if active_conn:
            try:
                await asyncio.to_thread(active_conn.__exit__, None, None, None)
                logger.info("Deepgram STT connection cleaned up.")
            except Exception:
                pass

