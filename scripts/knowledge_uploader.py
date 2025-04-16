#!/usr/bin/env python3
"""Standalone script for uploading knowledge to the vector store."""

import os
import sys
import logging
import asyncio
import hashlib
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
import json

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.knowledge.vector_store import VectorStore
from src import config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class KnowledgeUploader:
    """Handles knowledge upload to vector store."""
    
    def __init__(self):
        """Initialize the uploader with vector store."""
        self.vector_store = VectorStore()
        
    async def upload_file(self, 
                         file_path: str, 
                         query: str,
                         topics: List[str]) -> Tuple[bool, List[str]]:
        """Upload a file to the vector store."""
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                logger.error(f"File not found: {file_path}")
                return False, []
                
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            if not content:
                logger.error(f"File is empty: {file_path}")
                return False, []
                
            # Extract keywords for the entire document
            keywords = self.vector_store._extract_keywords(content)
            
            # Prepare base metadata
            base_metadata = {
                "source": "file_upload",
                "model": "manual_upsert",
                "keywords": keywords,
                "topics": topics,
                "query": query,
                "full_text": content
            }
            
            # Get chunks and embeddings
            chunks = self.vector_store._chunk_text(content)
            if not chunks:
                logger.warning(f"Document resulted in no chunks.")
                return False, []

            embeddings = await self.vector_store._get_embeddings(chunks)
            if not embeddings or len(embeddings) != len(chunks):
                logger.error(f"Failed to generate embeddings for chunks")
                return False, []

            # Prepare records for upsert
            records_to_upsert = []
            chunk_ids = []
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                # Generate unique ID for each chunk
                m = hashlib.sha256()
                m.update(f"{query}_{chunk}".encode('utf-8'))
                chunk_id = f"kb_{m.hexdigest()[:16]}"
                chunk_ids.append(chunk_id)
                
                # Create metadata for this chunk
                chunk_metadata = {
                    **base_metadata,
                    "text_snippet": chunk[:200]
                }
                
                records_to_upsert.append({
                    "id": chunk_id,
                    "values": embedding,
                    "metadata": chunk_metadata
                })
            
            # Upsert in batches
            batch_size = 100
            for i in range(0, len(records_to_upsert), batch_size):
                batch = records_to_upsert[i:i + batch_size]
                self.vector_store.index.upsert(vectors=batch)
            
            logger.info(f"Successfully uploaded file {file_path} ({len(chunks)} chunks)")
            return True, chunk_ids
                
        except Exception as e:
            logger.error(f"Error uploading file {file_path}: {e}", exc_info=True)
            return False, []
            
    async def upload_text(self, 
                         text: str, 
                         query: str,
                         topics: List[str]) -> Tuple[bool, List[str]]:
        """Upload text directly to the vector store."""
        try:
            if not text.strip():
                logger.error("Empty text provided")
                return False, []
                
            # Extract keywords for the entire document
            keywords = self.vector_store._extract_keywords(text)
            
            # Prepare base metadata
            base_metadata = {
                "source": "direct_text",
                "model": "manual_upsert",
                "keywords": keywords,
                "topics": topics,
                "query": query,
                "full_text": text
            }
            
            # Get chunks and embeddings
            chunks = self.vector_store._chunk_text(text)
            if not chunks:
                logger.warning(f"Document resulted in no chunks.")
                return False, []

            embeddings = await self.vector_store._get_embeddings(chunks)
            if not embeddings or len(embeddings) != len(chunks):
                logger.error(f"Failed to generate embeddings for chunks")
                return False, []

            # Prepare records for upsert
            records_to_upsert = []
            chunk_ids = []
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                # Generate unique ID for each chunk
                m = hashlib.sha256()
                m.update(f"{query}_{chunk}".encode('utf-8'))
                chunk_id = f"kb_{m.hexdigest()[:16]}"
                chunk_ids.append(chunk_id)
                
                # Create metadata for this chunk
                chunk_metadata = {
                    **base_metadata,
                    "text_snippet": chunk[:200]
                }
                
                records_to_upsert.append({
                    "id": chunk_id,
                    "values": embedding,
                    "metadata": chunk_metadata
                })
            
            # Upsert in batches
            batch_size = 100
            for i in range(0, len(records_to_upsert), batch_size):
                batch = records_to_upsert[i:i + batch_size]
                self.vector_store.index.upsert(vectors=batch)
            
            logger.info(f"Successfully uploaded text ({len(chunks)} chunks)")
            return True, chunk_ids
                
        except Exception as e:
            logger.error(f"Error uploading text: {e}", exc_info=True)
            return False, []

async def main():
    """Main interactive function."""
    uploader = KnowledgeUploader()
    
    print("\n=== Knowledge Base Uploader ===")
    print("1. Upload a file")
    print("2. Enter text directly")
    print("3. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            file_path = input("Enter the path to the file: ").strip()
            if not os.path.exists(file_path):
                print(f"Error: File not found: {file_path}")
                continue
                
            query = input("Enter a descriptive query for this content: ").strip()
            if not query:
                print("Error: Query is required")
                continue
                
            topics_str = input("Enter topics (comma-separated): ").strip()
            topics = [t.strip() for t in topics_str.split(",")] if topics_str else []
                
            success, chunk_ids = await uploader.upload_file(file_path, query, topics)
            if success:
                print("Upload successful!")
                print("\nGenerated chunk IDs:")
                for i, chunk_id in enumerate(chunk_ids, 1):
                    print(f"{i}. {chunk_id}")
            else:
                print("Upload failed!")
            
        elif choice == "2":
            print("\nEnter your text (press Ctrl+D on Unix or Ctrl+Z on Windows to finish):")
            text = []
            try:
                while True:
                    line = input()
                    text.append(line)
            except EOFError:
                pass
                
            text_content = "\n".join(text)
            if not text_content.strip():
                print("Error: No text provided")
                continue
                
            query = input("Enter a descriptive query for this content: ").strip()
            if not query:
                print("Error: Query is required")
                continue
                
            topics_str = input("Enter topics (comma-separated): ").strip()
            topics = [t.strip() for t in topics_str.split(",")] if topics_str else []
                
            success, chunk_ids = await uploader.upload_text(text_content, query, topics)
            if success:
                print("Upload successful!")
                print("\nGenerated chunk IDs:")
                for i, chunk_id in enumerate(chunk_ids, 1):
                    print(f"{i}. {chunk_id}")
            else:
                print("Upload failed!")
            
        elif choice == "3":
            print("Exiting...")
            break
            
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    asyncio.run(main()) 