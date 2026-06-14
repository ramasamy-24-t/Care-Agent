"""
agents/orchestrator.py

Orchestrator Agent — the central brain of the FarAway multi-agent system.

Responsibilities
----------------
* Receive a raw user message.
* Use Azure OpenAI to classify the intent (onboarding / booking / rag).
* Route the message to the correct specialist agent.
* Return a unified response envelope.

Routing is done via a structured LLM call that is forced to produce a
JSON object with a single key "agent".  No direct agent-to-agent
communication occurs; every request passes through this orchestrator.
"""

import json
import logging
from typing import Any, Dict

from services.azure_openai import AzureOpenAIService
from services.session_manager import SessionManager
from agents.onboarding import OnboardingAgent
from agents.booking import BookingAgent
from agents.rag import RAGAgent
from vector_extraction.db import normalize_phone_number

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt that forces the LLM to return clean JSON only
# ---------------------------------------------------------------------------
ROUTING_SYSTEM_PROMPT = """
You are an intent classification engine for a customer support system that
handles consumer electronics and home appliances.

Your ONLY job is to read the user's message and decide which support agent
should handle it.

Available agents and their responsibilities:
- "onboarding"  : Product registration, warranty activation, new customer setup,
                  setting up an account, adding a device/appliance.
- "booking"     : Scheduling or booking a service visit, technician appointment,
                  repair request, service call.
- "rag"         : General knowledge questions about products, policies, warranty
                  terms, how something works, FAQs, AMC plans, troubleshooting tips.

Rules:
1. Respond with ONLY a valid JSON object — no markdown, no explanation.
2. The JSON must contain exactly one key: "agent".
3. The value must be exactly one of: "onboarding", "booking", or "rag".
4. When uncertain, default to "rag".

Examples:
  User: "I want to register my new air conditioner."
  Response: {"agent": "onboarding"}

  User: "I recently bought a SmartTV X55"
  Response: {"agent": "onboarding"}

  User: "Book a service visit for Friday."
  Response: {"agent": "booking"}

  User: "What is covered under my warranty?"
  Response: {"agent": "rag"}
""".strip()


class OrchestratorAgent:
    """
    Routes incoming messages to the appropriate specialist agent.

    Usage
    -----
        orchestrator = OrchestratorAgent()
        result = await orchestrator.route_message("Book a technician for Monday")
    """

    VALID_AGENTS = {"onboarding", "booking", "rag"}

    def __init__(self) -> None:
        self.llm = AzureOpenAIService()
        self.session = SessionManager()
        self.agents: Dict[str, Any] = {
            "onboarding": OnboardingAgent(),
            "booking": BookingAgent(),
            "rag": RAGAgent(),
        }
        logger.info("OrchestratorAgent initialised with agents: %s", list(self.agents.keys()))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _classify_intent(self, message: str, history: list = None) -> str:
        """
        Ask Azure OpenAI which agent should handle the message.

        Returns one of: "onboarding", "booking", "rag".
        Falls back to "rag" on any parsing or API error.
        """
        logger.info("Classifying intent for message: %r", message)

        # Fast path: check for unambiguous keywords to bypass LLM classification latency
        clean_msg = message.lower()
        onboarding_keywords = {"register", "onboard", "registration", "activation", "warranty activation", "activate warranty", "new product"}
        booking_keywords = {"book", "technician", "appointment", "schedule", "service visit", "repair", "fix", "technician visit"}
        
        has_onboarding = any(kw in clean_msg for kw in onboarding_keywords)
        has_booking = any(kw in clean_msg for kw in booking_keywords)
        
        if has_booking and not has_onboarding:
            logger.info("Fast-path classified intent as: booking")
            return "booking"
        if has_onboarding and not has_booking:
            logger.info("Fast-path classified intent as: onboarding")
            return "onboarding"

        try:
            prompt = ""
            if history:
                prompt += "Recent conversation history:\n"
                for m in history:
                    prompt += f"{m['role'].capitalize()}: {m['content']}\n"
                prompt += "\n"
            prompt += f"Latest User Message: {message}"

            raw_response = self.llm.chat_completion(
                prompt=prompt,
                system_prompt=ROUTING_SYSTEM_PROMPT,
                temperature=0.1,  # Low temperature for deterministic classification (avoids vLLM 0.0 bugs)
                max_tokens=30,   # Reduced to minimize generation latency
            )

            logger.debug("Raw intent classification response: %r", raw_response)

            # Strip potential markdown fences the model may still add
            clean = raw_response.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

            parsed = json.loads(clean)
            agent_name = parsed.get("agent", "rag").lower().strip()

            if agent_name not in self.VALID_AGENTS:
                logger.warning(
                    "LLM returned unknown agent '%s', defaulting to 'rag'.", agent_name
                )
                return "rag"

            logger.info("Intent classified as agent: '%s'", agent_name)
            return agent_name

        except json.JSONDecodeError as exc:
            logger.error(
                "Failed to parse JSON from intent classification: %s. Raw: %r",
                exc, raw_response if "raw_response" in dir() else "N/A",
            )
            return "rag"
        except Exception as exc:
            logger.error("Intent classification failed: %s", exc)
            return "rag"

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def route_message(self, message: str, phone_number: str = None, channel: str = "text") -> Dict[str, Any]:
        """
        ...
        """
        if phone_number:
            phone_number = normalize_phone_number(phone_number)
            
        logger.info("OrchestratorAgent received message: %r from %s on channel %s", message, phone_number, channel)

        # Intercept general greetings to return a warm, branded welcome message
        clean_msg = message.strip().lower().rstrip(".!?")
        if clean_msg in {"hi", "hello", "hey", "start", "welcome", "greetings"}:
            if channel == "voice":
                welcome_msg = "Welcome to NovaTech Support. I am your voice assistant. How can I help you today?"
            else:
                welcome_msg = (
                    "Welcome to NovaTech Support! 🌟\n\n"
                    "I'm your customer support assistant, available 24/7. I can help you with anything you need for our products—right from answering questions and registering your product to booking technician visits.\n\n"
                    "How can I help you today?"
                )
            return {
                "agent": "orchestrator",
                "result": {
                    "success": True,
                    "action": "welcome",
                    "message": welcome_msg
                }
            }

        # Step 1 — Classify intent
        history = []
        if phone_number:
            history = self.session.get_history(phone_number, limit=4)
        agent_name = self._classify_intent(message, history=history)

        # Step 2 — Dispatch to the selected agent
        agent = self.agents[agent_name]
        logger.info("Routing to agent: '%s'", agent_name)

        try:
            result = agent.run(message, phone_number=phone_number, channel=channel)
        except Exception as exc:
            logger.error(
                "Agent '%s' raised an exception while processing message: %s",
                agent_name,
                exc,
            )
            result = {
                "success": False,
                "action": agent_name,
                "message": (
                    "An internal error occurred while processing your request. "
                    "Please try again or contact support."
                ),
                "error": str(exc),
            }

        response = {
            "agent": agent_name,
            "result": result,
        }

        logger.info(
            "OrchestratorAgent returning response from agent '%s': %s",
            agent_name,
            result,
        )
        return response
