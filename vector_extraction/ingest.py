"""
Vector Ingestion Script
Extracts text and tables from PDF, generates embeddings, and stores them in Cosmos DB.
"""

import os
import sys
import logging
from uuid import uuid4

# Add the project root to sys.path so we can import our services
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from services.azure_openai import AzureOpenAIService
from vector_extraction.db import get_db_collection, setup_vector_index

try:
    from unstructured.partition.pdf import partition_pdf
    from unstructured.chunking.title import chunk_by_title
except ImportError:
    print("Please install unstructured: pip install unstructured[pdf]")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PDF_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'NovaTech_Comprehensive_Support_Manual.pdf'))

def extract_and_chunk_pdf(pdf_path: str):
    """
    Parses the PDF and returns a list of chunks.
    Uses strategy="fast" to avoid heavy OCR requirements on Windows if possible.
    Includes table extraction.
    """
    logger.info(f"Parsing PDF: {pdf_path}")
    
    # We use 'fast' strategy if possible, but unstructured might fall back or require 'hi_res' for tables.
    # The user specifically mentioned unstructured io[tables], so we enable infer_table_structure.
    # Note: 'hi_res' strategy is typically required for infer_table_structure=True.
    elements = partition_pdf(
        filename=pdf_path,
        strategy="hi_res",
        infer_table_structure=True,
        chunking_strategy="by_title",
        max_characters=1500,
        new_after_n_chars=1200,
        combine_text_under_n_chars=500
    )
    
    # Elements are already chunked because we used chunking_strategy="by_title" in partition_pdf
    return elements

def main():
    if not os.path.exists(PDF_PATH):
        logger.error(f"PDF not found at {PDF_PATH}")
        return

    logger.info("Initializing Azure OpenAI Service...")
    openai_service = AzureOpenAIService()
    
    logger.info("Setting up database...")
    collection = get_db_collection()
    setup_vector_index(collection)
    
    chunks = extract_and_chunk_pdf(PDF_PATH)
    logger.info(f"Extracted {len(chunks)} chunks from the PDF.")
    
    documents_to_insert = []
    
    logger.info("Generating embeddings and preparing documents...")
    for i, chunk in enumerate(chunks):
        text = chunk.text
        if not text.strip():
            continue
            
        try:
            # Generate vector embedding using 1536 dimensions
            embedding = openai_service.get_embedding(text, dimensions=1536)
            
            # Prepare MongoDB document
            doc = {
                "_id": str(uuid4()),
                "text": text,
                "metadata": chunk.metadata.to_dict() if hasattr(chunk, "metadata") else {},
                "embedding": embedding
            }
            documents_to_insert.append(doc)
            
            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i + 1}/{len(chunks)} chunks...")
                
        except Exception as e:
            logger.error(f"Error processing chunk {i}: {e}")
            
    if documents_to_insert:
        logger.info(f"Inserting {len(documents_to_insert)} documents into Cosmos DB...")
        try:
            # Clear existing data (optional, useful for clean ingestion)
            # collection.delete_many({}) 
            
            collection.insert_many(documents_to_insert)
            logger.info("Successfully ingested all documents.")
        except Exception as e:
            logger.error(f"Failed to insert documents: {e}")
    else:
        logger.warning("No documents to insert.")

if __name__ == "__main__":
    main()
