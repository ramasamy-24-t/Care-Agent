import logging
from datetime import datetime
from typing import List, Dict, Any

from vector_extraction.db import get_sessions_collection, normalize_phone_number

logger = logging.getLogger(__name__)

class SessionManager:
    """
    Manages conversational memory using Cosmos DB.
    Stores messages by phone number to maintain context.
    """

    def __init__(self):
        try:
            self.collection = get_sessions_collection()
            logger.info("SessionManager connected to Cosmos DB sessions.")
        except Exception as e:
            logger.error("SessionManager failed to connect to Cosmos DB: %s", e)
            self.collection = None

    def append_message(self, phone_number: str, agent_name: str, role: str, content: str) -> None:
        """
        Append a single message to the user's session history.
        role: "user" or "assistant"
        """
        if self.collection is None or not phone_number:
            return
            
        phone_number = normalize_phone_number(phone_number)
        doc = {
            "phone_number": phone_number,
            "agent_name": agent_name,
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
        
        try:
            self.collection.insert_one(doc)
        except Exception as e:
            logger.error("Failed to append message to session: %s", e)

    def get_history(self, phone_number: str, agent_name: str = None, limit: int = 5) -> List[Dict[str, str]]:
        """
        Retrieve the last N messages for a phone number.
        Returns a list of dicts: [{"role": "user", "content": "..."}, ...]
        """
        if self.collection is None or not phone_number:
            return []
            
        phone_number = normalize_phone_number(phone_number)
        query = {"phone_number": phone_number}
        if agent_name:
            query["agent_name"] = agent_name
            
        try:
            # Sort by timestamp descending to get newest, then reverse
            cursor = self.collection.find(query, {"_id": 0, "role": 1, "content": 1}).sort("timestamp", -1).limit(limit)
            history = list(cursor)
            history.reverse()
            return history
        except Exception as e:
            logger.error("Failed to fetch session history: %s", e)
            return []
