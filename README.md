# CareAgent — Enterprise AI Multi-Agent Customer Support Platform

CareAgent is an enterprise-grade, always-on (24/7) customer support platform designed for Businesses to automate after-sales support, ticket booking, and customer onboarding. It orchestrates multiple specialized AI agents under a central cognitive orchestrator to handle complex customer requests fully autonomously, anytime, and across multiple channels.

The platform provides seamless, round-the-clock support through two real-time channels:
1. **WhatsApp (Twilio Webhook)**: For text, multi-modal image analysis, and voice note transcription.
2. **VoIP Phone Calls (Exotel WebSocket Stream)**: A low-latency, bidirectional voice bridge with real-time language detection, translation, and instant voice responses.

---

## 🛠️ Technology Stack

- **Core Framework**: [FastAPI](https://fastapi.tiangolo.com/) & [Uvicorn](https://www.uvicorn.org/) (Async Python web server)
- **AI Models & Orchestration**: 
  - [Azure OpenAI Service](file:///./services/azure_openai.py) (GPT models for orchestration routing, agent reasoning, vision descriptions, and translation)
  - Custom Rule-Based Intent Classifiers (acting as high-speed overrides)
- **Database & Memory**: 
  - [Azure Cosmos DB for MongoDB (vCore)](file:///./vector_extraction/db.py) (Stores conversational history for session context and knowledge bases)
- **RAG Engine**:
  - Custom [Hybrid Search](file:///./services/search.py) combining dense vector embeddings (1536-dimensional via Azure OpenAI) with regex-based keyword search
  - [Reciprocal Rank Fusion (RRF)](file:///./services/search.py#L71-L100) to merge and rank search results
- **Speech Processing**:
  - [Deepgram STT (Streaming API)](https://deepgram.com/) for real-time transcription with interim and finalized speech-to-text.
  - [Deepgram TTS (Speak API)](https://deepgram.com/) for high-quality audio synthesis (Linear16 8kHz PCM).
- **Communication Channels**:
  - [Twilio API](https://www.twilio.com/) (WhatsApp webhook, XML TwiML generation, and authenticated media retrieval)
  - [Exotel Streaming API](https://exotel.com/) (WebSocket audio streaming protocol using JSON payloads)

---

## 📐 System Architecture

The following diagram illustrates how incoming messages are handled, routed through the orchestrator, and integrated with the database and speech APIs:

```mermaid
graph TD
    %% Channels
    UserChat[Customer via Chat / Postman] -->|POST /chat| API[FastAPI Server]
    UserWA[Customer via WhatsApp] -->|Twilio HTTP Webhook| API
    UserCall[Customer via Phone Call] -->|WebSocket /ws| API

    %% Webhook Processing & Speech Tasks
    subgraph API Gateway / Endpoints
        API -->|Direct Text| ChatHandler[chat Endpoint]
        API -->|Incoming TwiML Form| WAHandler[whatsapp_webhook]
        API -->|Bidirectional WebSockets| WSHandler[websocket_endpoint]
    end

    %% Audio Processing (Voice Bridge Only)
    subgraph Real-Time Voice Processing
        WSHandler <-->|Raw PCM / Media Packets| ExotelProtocol[Exotel Protocol Parser]
        WSHandler -->|STT Stream| DeepgramSTT[Deepgram STT Client]
        DeepgramSTT -->|Voice Transcription| TranscriptQueue[(Transcript Queue)]
        TranscriptQueue -->|Spoken Text| WSHandler
        WSHandler -->|Text-to-Speech| DeepgramTTS[Deepgram TTS Client]
        DeepgramTTS -->|PCM Audio Streams| WSHandler
    end

    %% Orchestrator & Multi-Agent System
    subgraph Cognitive Core
        ChatHandler -->|Raw Text| Orch[OrchestratorAgent]
        WAHandler -->|Transcribed Text / Image Description| Orch
        WSHandler -->|Transcribed Text / Translation| Orch
        
        Orch -->|1. Retrieve Context| SessionManager[SessionManager]
        SessionManager <-->|Read / Write History| SessionsDB[(Cosmos DB: Sessions)]
        
        Orch -->|2. Route Intent| IntentClassifier[Intent Classifier LLM]
        
        IntentClassifier -->|onboarding| Onboarding[OnboardingAgent]
        IntentClassifier -->|booking| Booking[BookingAgent]
        IntentClassifier -->|rag| RAG[RAGAgent]
    end

    %% Agent Integrations
    subgraph Agent Execution & Data Layers
        Onboarding <-->|Create / Read| RegsDB[(Cosmos DB: Registrations)]
        Booking <-->|Check Warranty & Create| TicketsDB[(Cosmos DB: Service Tickets)]
        
        RAG -->|Query| HybridSearch[Hybrid Search Engine]
        HybridSearch -->|1. Vector Match| VectorSearch[Cosmos Vector Search]
        HybridSearch -->|2. Key Match| RegexSearch[Regex Keyword Search]
        
        VectorSearch & RegexSearch <-->|RRF Ranking| KB_DB[(Cosmos DB: Knowledge Base)]
    end

    %% Output
    Onboarding & Booking & RAG -->|Agent Response Envelope| Orch
    Orch -->|Formatted Response| API
```

---

## 📂 Project Directory Structure

```
./
│
├── agents/                           # Core multi-agent logic
│   ├── __init__.py
│   ├── booking.py                    # Service tickets and bookings agent
│   ├── onboarding.py                 # Product registrations and onboarding agent
│   ├── orchestrator.py               # Main router and intent classifier
│   └── rag.py                        # Retrieval-Augmented Generation agent
│
├── services/                         # Shared services and utilities
│   ├── __init__.py
│   ├── azure_openai.py               # Azure OpenAI wrapper (chat, embeddings)
│   ├── search.py                     # Vector + Text Hybrid search engine
│   ├── session_manager.py            # MongoDB session tracking (conversation memory)
│   └── translation.py                # Multi-lingual translation layer
│
├── vector_extraction/                # Knowledge Base Ingestion
│   ├── db.py                         # MongoDB collection connections and indexes
│   └── ingest.py                     # Unstructured PDF processing and indexing script
│
├── main.py                           # FastAPI Entrypoint & WebSocket / Webhook server
├── whatsapp.py                       # Standalone script for sending outgoing Twilio messages
├── requirements.txt                  # Python dependencies
├── .env.example                      # Environment variables template
├── tv.md                             # Technical design manual
├── NovaTech_Comprehensive_Support_Manual.pdf # Source knowledge document
└── voice_agent_prompts_and_spec.txt  # Spec configurations for the voice bridge
```

---

## 🔌 API & Communication Endpoints

### 1. Health Check
* **Endpoint**: `GET /`
* **Purpose**: Verify that the application is running and the orchestrator has started.
* **Response**:
```json
{
  "application": "CareAgent",
  "status": "running",
  "version": "1.0.0"
}
```

### 2. Direct Chat Interface
* **Endpoint**: `POST /chat`
* **Request Body**:
```json
{
  "message": "I want to register my newly bought SmartTV"
}
```
* **Response**:
```json
{
  "agent": "onboarding",
  "result": {
    "success": true,
    "action": "onboarding_in_progress",
    "message": "Congratulations on your new TV! I can help you register it. Could you please share the product model number? It is usually written on the box or back of the unit as NTV-X55, NAP-PRO, or NRO-AQ1."
  }
}
```

### 3. Twilio WhatsApp Webhook
* **Endpoint**: `POST /whatsapp`
* **Request Format**: `application/x-www-form-urlencoded` (standard Twilio payload)
* **Features**:
  - Auto-downloads and transcribes incoming voice notes (via Deepgram).
  - Acknowledges images and attempts vision-based context analysis (via Azure OpenAI).
  - Automatically translates Markdown to WhatsApp formatting tags (e.g. `**bold**` -> `*bold*`).
  - Returns XML matching TwiML standard protocols.

### 4. Exotel VoIP WebSocket Bridge
* **Endpoint**: `WebSocket /ws?lang=<language_code>`
* **Query Parameters**:
  - `lang`: `select` (activates interactive voice menu), `en`, `hi`, `ta`, `te`, `ml`, `es`
* **Voice Payload Specification**:
  - Exotel expects raw bidirectional audio streams.
  - JSON schemas map as `{"event": "start", "streamSid": "..."}`, `{"event": "media", "media": {"payload": "base64_raw_pcm"}}`, `{"event": "stop"}`.
  - Generates Linear16 8kHz Mono PCM audio in exact 3,200-byte (200ms) chunks to prevent Exotel buffers from timing out.
  - **Latency Masking**: Intercepts the end of user speech and streams pre-compiled, Romanized spoken fillers (e.g., *"Ek second rukiyega..."* for Hindi, *"Oru nimidam, irunga..."* for Tamil) instantly while Azure OpenAI generates and translates the final agent response.

---

## ⚙️ Environment Variables (`.env`)

Create a `.env` file in the project root based on the [.env.example](file:///./.env.example) template:

| Variable Name | Required | Description |
|---|---|---|
| `AZURE_OPENAI_ENDPOINT` | Yes | Endpoint URL of your Azure OpenAI instance. |
| `AZURE_OPENAI_API_KEY` | Yes | Security key for the Azure OpenAI resource. |
| `AZURE_OPENAI_API_VERSION` | No | API version (Default: `2024-10-21`). |
| `AZURE_OPENAI_CHAT_DEPLOYMENT` | Yes | Azure deployment name for the chat LLM (e.g. GPT-4o). |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | Yes | Azure deployment name for the embedding model (e.g. text-embedding-3-large). |
| `AZURE_COSMO_DB` | Yes | Cosmos DB (MongoDB API) connection string. |
| `account_sid` | Yes | Twilio Account SID (used to authenticate voice downloads). |
| `auth_token` | Yes | Twilio Auth Token (used to authenticate voice downloads). |
| `DEEPGRAM_API_KEY` | Yes | Deepgram API key for real-time STT and audio generation. |

---

## 🚀 Setup & Execution Guide

### 1. Prerequisites
- **Python**: Version `3.10` or higher
- **Node.js / npm**: Required for running the localtunnel sandbox

### 2. Installation
Create and activate a virtual environment, then install dependencies:
```bash
# Create virtual environment
python -m venv venv

# Activate on Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 3. Knowledge Base Ingestion (First Time Setup)
Ingest the support documentation PDF into the Azure Cosmos DB vector index:
```bash
# Run unstructured PDF extraction and database ingestion
python vector_extraction/ingest.py
```

### 4. Running the Web Server
Launch the application locally on port `8000`:
```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

### 5. Running Localtunnel (Sandbox Testing)
To map the local server to a public sandbox domain for Exotel/Twilio webhooks:
```bash
npx -y localtunnel --port 8000 --subdomain six-days-sleep
```
The server will now be exposed securely at:
- Webhooks: `https://six-days-sleep.loca.lt/whatsapp`
- WebSocket: `wss://six-days-sleep.loca.lt/ws`

---

## 🤖 Specialist Support Agents (Configurable for any Business)

CareAgent uses a modular multi-agent architecture. While configured out-of-the-box for a consumer brand (NovaTech) as a demonstration, the agents are designed to plug into any business API or database, delivering consistent support anytime:

### 1. Onboarding & Registration Agent (`onboarding`)
- **Business Purpose**: Automates product registration, warranty activation, account onboarding, or service subscription setups.
- **Protocol**: Collects model numbers, serial numbers, and purchase dates, validates them in real-time, registers the customer in Cosmos DB, and links their contact info for future personalization.

### 2. Service Booking & Ticketing Agent (`booking`)
- **Business Purpose**: Handles booking dispatches, maintenance calls, customer service appointments, or technician visits.
- **Protocol**: Detects caller identity, checks warranty status in Cosmos DB, negotiates preferred appointment dates/locations, generates unique service tickets, and queues them for scheduling.

### 3. RAG Knowledge & Troubleshooting Agent (`rag`)
- **Business Purpose**: Instantly answers product FAQs, troubleshooting steps, warranty terms, or service guidelines 24/7.
- **Protocol**: Performs vector search on the query, matches keywords using local regular expressions, combines relevance rankings via Reciprocal Rank Fusion, and crafts a concise response grounded in the ingested product manual.
