"""
agents/booking.py

Booking Agent — handles service visit scheduling and technician appointments.
"""

import logging
import re
import uuid
from datetime import datetime
from typing import Any, Dict, Optional

from services.azure_openai import AzureOpenAIService
from services.session_manager import SessionManager
from vector_extraction.db import get_registrations_collection, get_service_tickets_collection, normalize_phone_number

logger = logging.getLogger(__name__)

BOOKING_SYSTEM_PROMPT = """
You are a service booking assistant for NovaTech, a consumer electronics and
home appliance company.

Your job is to help customers book a service visit or technician appointment.

The booking process has these steps:
1. Understand what product needs service (appliance type and model if possible).
2. Understand the issue/complaint being reported.
3. Confirm or collect the preferred service date.
4. Confirm the customer's address (city/area at minimum).
5. Generate a booking confirmation.

Rules:
- Be warm, professional, and efficient.
- Ask for ONE missing piece of information at a time.
- If the customer already provided date/time, acknowledge it explicitly.
- Mention that a technician will be assigned and they will receive a call.
- Keep responses under 100 words.
- NEVER ask the customer for product IDs, serial numbers, or registration IDs. Just ask which product they have (e.g., SmartTV, AirPure, or AquaFlow RO).

{context_block}
""".strip()


class BookingAgent:
    """Handles service booking and technician visit scheduling."""

    _DATE_PATTERN = re.compile(
        r"\b("
        r"today|tomorrow|day after tomorrow|"
        r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
        r"next\s+\w+|this\s+\w+|"
        r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
        r"\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
        r"may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|"
        r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r")\b",
        re.IGNORECASE,
    )

    def __init__(self) -> None:
        self.llm = AzureOpenAIService()
        self.session = SessionManager()
        
        try:
            self.reg_collection = get_registrations_collection()
            self.ticket_collection = get_service_tickets_collection()
        except Exception as e:
            logger.error("Failed to connect to Cosmos DB collections for booking: %s", e)
            self.reg_collection = None
            self.ticket_collection = None
            
        logger.info("BookingAgent initialised.")

    def _extract_date(self, message: str) -> Optional[str]:
        match = self._DATE_PATTERN.search(message)
        return match.group(0) if match else None

    def _check_warranty(self, phone_number: str) -> Dict[str, Any]:
        """Check registrations for the phone number."""
        if self.reg_collection is None or not phone_number:
            return {"status": "unknown"}
            
        phone_number = normalize_phone_number(phone_number)
        regs = list(self.reg_collection.find({"phone_number": phone_number}))
        if not regs:
            return {"status": "unregistered"}
            
        if len(regs) == 1:
            reg = regs[0]
            # Simple 1-year logic based on purchase_date (assume string format or simple parse)
            # In a real app, use strict datetime parsing
            return {"status": "found", "product": reg}
        
        return {"status": "multiple_found", "products": regs}

    def run(self, message: str, phone_number: str = None, channel: str = "text") -> Dict[str, Any]:
        if phone_number:
            phone_number = normalize_phone_number(phone_number)
            
        logger.info("BookingAgent processing message: %r (phone: %s) on channel %s", message, phone_number, channel)

        if phone_number:
            self.session.append_message(phone_number, "booking", "user", message)
            
        history = self.session.get_history(phone_number, limit=6)
        history_text = " ".join([m["content"] for m in history]) if history else message

        detected_date = self._extract_date(message)
        
        # Determine contextual instructions based on warranty
        context_instructions = ""
        warranty_status_log = "unknown"
        active_registration_id = None
        
        if phone_number:
            warranty_info = self._check_warranty(phone_number)
            if warranty_info["status"] == "unregistered":
                context_instructions = (
                    "The user has no registered products. Ask the user which product "
                    "(e.g., SmartTV, AirPure, or AquaFlow RO) they need service for. "
                    "Do NOT ask the customer for serial number, registration ID, or product ID. "
                    "If the user has already specified the product they need help with (e.g. they mentioned TV, SmartTV, or NT x55), "
                    "do NOT ask for any ID; acknowledge the product and ask for the issue or booking details."
                )
            elif warranty_info["status"] == "multiple_found":
                context_instructions = (
                    "The user has multiple registered products. Ask them which product "
                    "they are calling about. Do NOT ask for serial numbers or registration IDs."
                )
            elif warranty_info["status"] == "found":
                prod = warranty_info["product"]
                active_registration_id = prod.get("registration_id")
                # Assume under warranty for simplicity, or add explicit date parsing
                context_instructions = (
                    f"The user has a registered {prod.get('model')} (Reg ID: {active_registration_id}). "
                    f"Warranty Valid: Proceed with free booking. Do NOT ask for any product or registration IDs."
                )
                warranty_status_log = "in_warranty"

        # Check if they are confirming the booking (simplified logic: if they provided date and city is assumed or they say yes)
        # We will let LLM decide and we just parse the LLM's response to see if it acts like a confirmation.
        
        system_prompt = BOOKING_SYSTEM_PROMPT.format(context_block=f"ADDITIONAL CONTEXT:\n{context_instructions}")
        if channel == "voice":
            system_prompt += (
                "\n- CRITICAL (VOICE CHANNEL): The customer is speaking to you on a live phone call.\n"
                "- Keep your response extremely concise, under 30 words, and focused on answering the immediate question or asking for the next single piece of information.\n"
                "- Write purely as spoken dialogue. DO NOT use markdown formatting, bold text, lists, dashes, or bullet points."
            )
        
        conversation_context = ""
        if history:
            conversation_context = "Recent conversation:\n"
            for m in history:
                conversation_context += f"{m['role'].capitalize()}: {m['content']}\n"
        else:
            conversation_context = f"User: {message}\n"
            
        user_prompt = (
            f"{conversation_context}\n"
            f"Please respond to the customer to continue the booking flow."
        )

        try:
            reply = self.llm.chat_completion(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.3,
                max_tokens=150 if channel == "text" else 50,
            )
        except Exception as exc:
            logger.error("BookingAgent LLM call failed: %s", exc)
            reply = "I can help with that. Could you please share a preferred date and city for the technician visit?"

        # If the LLM generates a confirmation-like response or asks them to wait for a call, we generate a ticket
        booking_ref = None
        if "technician" in reply.lower() and "confirm" in reply.lower() or "reference" in reply.lower():
            booking_ref = "TKT-" + str(uuid.uuid4()).upper()[:8]
            if channel == "voice":
                reply = reply.replace("\n", " ").strip() + f" Your booking reference is {booking_ref}."
            else:
                reply += f"\nYour booking reference is {booking_ref}."
            
            if self.ticket_collection is not None:
                ticket_doc = {
                    "ticket_id": booking_ref,
                    "phone_number": phone_number,
                    "registration_id": active_registration_id,
                    "issue": "Extracted from chat", # Simplify for now
                    "city": "Unknown", # Let real CRM update this
                    "status": "pending_assignment",
                    "created_at": datetime.utcnow().isoformat() + "Z",
                    "warranty_status": warranty_status_log
                }
                self.ticket_collection.insert_one(ticket_doc)

        if phone_number:
            self.session.append_message(phone_number, "booking", "assistant", reply)

        action = "booking_in_progress"
        if booking_ref:
            action = "booking_confirmed"

        return {
            "success": True,
            "action": action,
            "message": reply,
            "booking_details": {
                "booking_reference": booking_ref,
                "preferred_date": detected_date,
            } if booking_ref else {}
        }
