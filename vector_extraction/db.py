"""
Database connection and setup for Cosmos DB (MongoDB vCore)
"""

import os
import logging
from typing import Optional, Any
from pymongo import MongoClient
from pymongo.collection import Collection
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DB_NAME = "faraway_db"
COLLECTION_NAME = "knowledge_base"
VECTOR_DIMENSIONS = 1536

_client: Optional[MongoClient] = None
_db_offline: bool = False

def get_db() -> Any:
    """Connects to Cosmos DB and returns the database object."""
    global _client, _db_offline
    if _db_offline:
        raise ConnectionError("Cosmos DB is marked offline due to previous connection failure.")
        
    if _client is None:
        load_dotenv()
        
        conn_str = os.getenv("AZURE_COSMO_DB")
        if not conn_str:
            raise ValueError("AZURE_COSMO_DB connection string is missing from environment variables.")
            
        logger.info("Connecting to Cosmos DB (initializing connection pool)...")
        try:
            # Set serverSelectionTimeoutMS to 2000ms (2 seconds) to avoid long hangs when offline
            client = MongoClient(conn_str, serverSelectionTimeoutMS=2000)
            # Ping to test connection
            client.admin.command('ping')
            _client = client
            logger.info("Successfully connected to Cosmos DB.")
        except Exception as e:
            _db_offline = True
            logger.error("Failed to connect to Cosmos DB during initialization. Marking database as offline. Error: %s", e)
            raise ConnectionError(f"Could not connect to Cosmos DB: {e}") from e
        
    return _client[DB_NAME]

def get_db_collection() -> Collection:
    """Returns the knowledge base collection."""
    db = get_db()
    return db[COLLECTION_NAME]

def get_registrations_collection() -> Collection:
    """Returns the product registrations collection."""
    db = get_db()
    return db["registrations"]

def get_service_tickets_collection() -> Collection:
    """Returns the service tickets collection."""
    db = get_db()
    return db["service_tickets"]

def get_sessions_collection() -> Collection:
    """Returns the conversation sessions collection."""
    db = get_db()
    return db["sessions"]

def setup_vector_index(collection: Collection, dimensions: int = VECTOR_DIMENSIONS):
    """
    Creates a cosmosSearch index for vector similarity search.
    """
    db = collection.database
    
    # Check if index already exists
    existing_indexes = collection.index_information()
    if "vectorSearchIndex" in existing_indexes:
        logger.info("Vector index 'vectorSearchIndex' already exists.")
        return

    logger.info(f"Creating vector index with {dimensions} dimensions using COS similarity...")
    
    command = {
        "createIndexes": collection.name,
        "indexes": [
            {
                "name": "vectorSearchIndex",
                "key": {
                    "embedding": "cosmosSearch"
                },
                "cosmosSearchOptions": {
                    "kind": "vector-ivf",
                    "numLists": 1,
                    "similarity": "COS",
                    "dimensions": dimensions
                }
            }
        ]
    }
    
    try:
        db.command(command)
        logger.info("Vector index created successfully.")
    except Exception as e:
        logger.error(f"Failed to create vector index: {e}")
        raise

def normalize_phone_number(phone: str) -> str:
    """Normalize phone number by stripping prefixes like whatsapp: or sip:"""
    if not phone:
        return ""
    return phone.replace("whatsapp:", "").replace("sip:", "").strip()

