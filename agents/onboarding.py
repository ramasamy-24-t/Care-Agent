"""
agents/onboarding.py

Onboarding Agent — handles customer product registration and onboarding.
"""

import logging
import re
import uuid
from datetime import datetime
from typing import Any, Dict

from services.azure_openai import AzureOpenAIService
from services.search import hybrid_search
from services.session_manager import SessionManager
from vector_extraction.db import get_registrations_collection, normalize_phone_number

logger = logging.getLogger(__name__)

ONBOARDING_SYSTEM_PROMPT = """
You are a friendly customer onboarding assistant for NovaTech, a consumer
electronics and home appliance company.

Your job is to help customers either:
1. Answer pre-sale questions about our products (comparing, features, etc).
2. Register their newly purchased products.

Currently, we only support these products:
- NovaTech SmartTV X55 (NTV-X55)
- NovaTech AirPure Pro (NAP-PRO)
- NovaTech AquaFlow RO (NRO-AQ1)

The registration process has these steps:
1. Collect the product model number.
2. Collect the product serial number (usually 8–16 alphanumeric characters).
3. Collect the date of purchase (DD/MM/YYYY or natural language like "last Friday").

Rules:
- Be warm and concise.
- Ask for ONE missing piece of information at a time.
- If the customer has already provided information, acknowledge it and ask for the next.
- Do NOT make up registration IDs or serial numbers.
- Always end your message with the next action or question.

KNOWLEDGE BASE CONTEXT (for pre-sale or product queries):
{context}
""".strip()

class OnboardingAgent:
    """Handles product registration and new customer onboarding."""

    _MODEL_PATTERN = re.compile(
        r"\b(NTV[-‑]?X55|NAP[-‑]?PRO|NRO[-‑]?AQ1|SmartTV[- ]?X55|AirPure[- ]?Pro|AquaFlow[- ]?RO|SmartTV|AirPure|AquaFlow|X55|NTVX55|NAPPRO|NROAQ1|NT[- ]?x55)\b",
        re.IGNORECASE
    )
    _SERIAL_PATTERN = re.compile(r"\b[A-Z0-9]{8,16}\b")
    _DATE_PATTERN = re.compile(
        r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
        r"today|yesterday|last\s+\w+|"
        r"\d{1,2}\s+\w+\s+\d{4})\b",
        re.IGNORECASE,
    )

    def __init__(self) -> None:
        self.llm = AzureOpenAIService()
        self.session = SessionManager()
        try:
            self.collection = get_registrations_collection()
            logger.info("OnboardingAgent connected to Cosmos DB registrations.")
        except Exception as e:
            logger.error("Failed to connect to registrations DB: %s", e)
            self.collection = None
        logger.info("OnboardingAgent initialised.")

    def _detect_registration_stage(self, history_text: str) -> Dict[str, bool]:
        """Scan conversation history to find provided fields."""
        return {
            "has_model": bool(self._MODEL_PATTERN.search(history_text)),
            "has_serial": bool(self._SERIAL_PATTERN.search(history_text)),
            "has_date": bool(self._DATE_PATTERN.search(history_text)),
        }
        
    def _extract_values(self, history_text: str) -> Dict[str, str]:
        """Extract exact values for DB insertion."""
        model_match = self._MODEL_PATTERN.search(history_text)
        serial_match = self._SERIAL_PATTERN.search(history_text)
        date_match = self._DATE_PATTERN.search(history_text)
        
        model_val = None
        if model_match:
            raw_model = model_match.group(0).lower()
            if "tv" in raw_model or "x55" in raw_model or "nt" in raw_model:
                model_val = "NTV-X55"
            elif "pure" in raw_model or "pro" in raw_model:
                model_val = "NAP-PRO"
            elif "flow" in raw_model or "aq1" in raw_model or "ro" in raw_model:
                model_val = "NRO-AQ1"
            else:
                model_val = model_match.group(0).upper()

        return {
            "model": model_val,
            "serial": serial_match.group(0).upper() if serial_match else None,
            "date": date_match.group(0) if date_match else None,
        }

    def run(self, message: str, phone_number: str = None, channel: str = "text") -> Dict[str, Any]:
        """Process a customer onboarding message."""
        if phone_number:
            phone_number = normalize_phone_number(phone_number)
            
        logger.info("OnboardingAgent processing message: %r (phone: %s) on channel %s", message, phone_number, channel)
        
        if phone_number:
            self.session.append_message(phone_number, "onboarding", "user", message)
            
        history = self.session.get_history(phone_number, limit=6)
        history_text = " ".join([m["content"] for m in history]) if history else message

        stage = self._detect_registration_stage(history_text)
        
        # Check if all fields collected and we haven't registered yet
        if stage["has_model"] and stage["has_serial"] and stage["has_date"] and self.collection is not None and phone_number:
            values = self._extract_values(history_text)
            existing = self.collection.find_one({"serial_number": values["serial"]})
            if not existing:
                reg_id = f"REG-{str(uuid.uuid4()).upper()[:8]}"
                doc = {
                    "registration_id": reg_id,
                    "phone_number": phone_number,
                    "model": values["model"],
                    "serial_number": values["serial"],
                    "purchase_date": values["date"],
                    "registered_at": datetime.utcnow().isoformat() + "Z"
                }
                self.collection.insert_one(doc)
                reply = f"Thank you! Your product {values['model']} has been successfully registered. Your Registration ID is {reg_id}."
                
                if phone_number:
                    self.session.append_message(phone_number, "onboarding", "assistant", reply)
                
                return {
                    "success": True,
                    "action": "registration_complete",
                    "message": reply,
                    "registration_id": reg_id
                }
            elif "successfully registered" not in history_text:
                # Attempt to prevent loop if user just repeats
                reply = f"It looks like this serial number ({values['serial']}) is already registered."
                if phone_number:
                    self.session.append_message(phone_number, "onboarding", "assistant", reply)
                return {
                    "success": True,
                    "action": "registration_duplicate",
                    "message": reply
                }

        # Otherwise, fetch RAG context and proceed with LLM
        chunks = hybrid_search(message, top_k=2)
        context = "\n".join([c.get("text", "") for c in chunks])
        system_prompt = ONBOARDING_SYSTEM_PROMPT.format(context=context)
        
        if channel == "voice":
            system_prompt += (
                "\n- CRITICAL (VOICE CHANNEL): The customer is speaking to you on a live phone call.\n"
                "- Keep your response extremely concise, under 30 words, and focused on answering the immediate question or asking for the next single piece of information.\n"
                "- Write purely as spoken dialogue. DO NOT use markdown formatting, bold text, lists, dashes, or bullet points."
            )
        
        # Build prompt using history
        conversation_context = ""
        if history:
            conversation_context = "Recent conversation:\n"
            for m in history:
                conversation_context += f"{m['role'].capitalize()}: {m['content']}\n"
        else:
            conversation_context = f"User: {message}\n"
            
        user_prompt = (
            f"{conversation_context}\n"
            f"Please respond to the customer and guide them to the next registration step, or answer their pre-sale question based on the knowledge base."
        )

        try:
            reply = self.llm.chat_completion(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.4,
                max_tokens=150 if channel == "text" else 50,
            )
        except Exception as exc:
            logger.error("OnboardingAgent LLM call failed: %s", exc)
            reply = "I'd be happy to help. Could you please share your product model number (e.g., NTV-X55)?"

        if phone_number:
            self.session.append_message(phone_number, "onboarding", "assistant", reply)

        return {
            "success": True,
            "action": "onboarding_in_progress",
            "message": reply
        }
