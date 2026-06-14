"""
agents/rag.py

RAG (Retrieval-Augmented Generation) Agent — answers customer knowledge queries.

Responsibilities
----------------
* Receive natural language questions about products, policies, and services.
* Retrieve relevant chunks using hybrid search with RRF from Cosmos DB.
* Build a rich system prompt dynamically.
* Use Azure OpenAI to generate accurate, grounded answers.
* Return structured responses.
"""

import logging
from typing import Any, Dict

from services.azure_openai import AzureOpenAIService
from services.search import hybrid_search
from services.session_manager import SessionManager
from vector_extraction.db import get_registrations_collection, normalize_phone_number

logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT_TEMPLATE = """
You are a knowledgeable customer support assistant for NovaTech, a consumer
electronics and home appliance company.

Use the following product and policy information to answer customer questions
accurately. If you don't know the answer based on this information, say so
honestly — do NOT fabricate facts.

{registered_products_block}

--- KNOWLEDGE BASE ---
{context}
--- END OF KNOWLEDGE BASE ---

Rules:
- Answer ONLY based on the knowledge base above or the registered products information if they are asking about their purchases.
- If they ask about information on products they purchased or registered, acknowledge what products they have registered: {registered_products_list}.
- If the answer is not in the knowledge base, say: "I don't have that specific
  information right now. Please contact our support team at 1800-FARAWAY
  or support@faraway.com for assistance."
- Be concise, friendly, and professional.
- Format lists with bullet points where appropriate.
- Respond in the same language or mixed-language style (e.g. Tamil-English code-switching / Tanglish) that the user is using.
""".strip()


class RAGAgent:
    """
    Answers customer knowledge queries using Azure OpenAI and dynamic
    retrieval from Azure Cosmos DB (MongoDB vCore) using hybrid search.
    """

    def __init__(self) -> None:
        self.llm = AzureOpenAIService()
        self.session = SessionManager()
        logger.info("RAGAgent initialised.")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self, message: str, phone_number: str = None, channel: str = "text") -> Dict[str, Any]:
        """
        ...
        """
        if phone_number:
            phone_number = normalize_phone_number(phone_number)
            
        logger.info("RAGAgent processing question: %r (phone: %s) on channel %s", message, phone_number, channel)

        if phone_number:
            self.session.append_message(phone_number, "rag", "user", message)

        history = self.session.get_history(phone_number, limit=5) if phone_number else []

        search_query = message
        # If we have history (more than just the current user message we just appended),
        # rewrite the query to incorporate context.
        if len(history) > 1:
            try:
                # Build context for rewriting
                rewrite_prompt = "Conversation history:\n"
                for m in history[:-1]:  # Exclude the latest user message
                    rewrite_prompt += f"{m['role'].capitalize()}: {m['content']}\n"
                rewrite_prompt += f"Latest user message: {message}\n\n"
                rewrite_prompt += (
                    "Based on the conversation history and the latest user message, "
                    "write a search query for our knowledge base in English. "
                    "If the user writes in a mixed or non-English language (like Tamil-English / Tanglish), "
                    "translate their underlying intent into a clean English search query. "
                    "The query should contain the product name and key keywords. Do not explain anything, just output the search query."
                )
                
                rewritten = self.llm.chat_completion(
                    prompt=rewrite_prompt,
                    system_prompt="You are an assistant that rewrites customer messages into standalone search queries.",
                    temperature=0.1,
                    max_tokens=64,
                )
                if rewritten.strip():
                    search_query = rewritten.strip()
                    logger.info("Rewrote RAG query to: %r", search_query)
            except Exception as e:
                logger.error("Failed to rewrite query, falling back to original message: %s", e)

        try:
            # Query registered products for this phone number
            reg_products = []
            if phone_number:
                try:
                    reg_collection = get_registrations_collection()
                    regs = list(reg_collection.find({"phone_number": phone_number}))
                    for r in regs:
                        model = r.get("model")
                        if model:
                            reg_products.append(model)
                except Exception as e:
                    logger.error("Failed to fetch registrations for RAG: %s", e)
            
            reg_products_block = ""
            reg_products_list = "No registered products found"
            if reg_products:
                reg_products_list = ", ".join(reg_products)
                reg_products_block = f"USER'S REGISTERED PRODUCTS: The customer has registered the following product(s): {reg_products_list}."

            chunks = hybrid_search(search_query)
            context = "\n\n".join([c.get("text", "") for c in chunks])
            
            if not context.strip():
                logger.warning("No context retrieved for the query.")
            
            system_prompt = RAG_SYSTEM_PROMPT_TEMPLATE.format(
                context=context,
                registered_products_block=reg_products_block,
                registered_products_list=reg_products_list
            )
            
            if channel == "voice":
                system_prompt += (
                    "\n- CRITICAL (VOICE CHANNEL): The customer is speaking to you on a live phone call.\n"
                    "- Keep your response extremely concise, under 30 words, and focused on answering the immediate question or asking for the next single piece of information.\n"
                    "- Write purely as spoken dialogue. DO NOT use markdown formatting, bold text, lists, dashes, or bullet points."
                )

            # Build final prompt with conversation context so assistant knows context
            user_prompt = ""
            if history:
                for m in history:
                    user_prompt += f"{m['role'].capitalize()}: {m['content']}\n"
                user_prompt += "Assistant:"
            else:
                user_prompt = f"User: {message}\nAssistant:"

            answer = self.llm.chat_completion(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.2,   # Low temperature for factual, consistent answers
                max_tokens=250 if channel == "text" else 50,
            )

            logger.info("RAGAgent generated answer (%d chars).", len(answer))

            if phone_number:
                self.session.append_message(phone_number, "rag", "assistant", answer)

            result: Dict[str, Any] = {
                "success": True,
                "action": "knowledge",
                "message": answer,
                "source": "azure_cosmos_db",
            }

        except Exception as exc:
            logger.error("RAGAgent LLM call failed: %s", exc)
            result = {
                "success": False,
                "action": "knowledge",
                "message": (
                    "I'm sorry, I was unable to retrieve an answer at this time. "
                    "Please contact our support team at 1800-FARAWAY or "
                    "support@faraway.com for assistance."
                ),
                "source": "fallback",
                "error": str(exc),
            }

        logger.info("RAGAgent returning result: %s", result)
        return result

