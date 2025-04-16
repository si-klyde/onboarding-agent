#!/usr/bin/env python3
"""Test script for Pinecone search functionality."""

import os
import sys
import logging
import asyncio
from typing import Optional, Dict, Any
from pathlib import Path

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

async def test_pinecone_search():
    """Test Pinecone search functionality."""
    vector_store = VectorStore()
    
    print("\n=== Pinecone Search Test ===")
    print("1. List all vectors in index")
    print("2. Search by document ID (will find all chunks)")
    print("3. Search by chunk ID")
    print("4. Semantic search")
    print("5. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == "1":
            try:
                # List all vectors in the index
                stats = vector_store.index.describe_index_stats()
                print(f"\nIndex Stats:")
                print(f"Total Vectors: {stats.total_vector_count}")
                print(f"Dimension: {stats.dimension}")
                print(f"Index Fullness: {stats.index_fullness}")
                
                # Get a sample of vectors
                sample = vector_store.index.query(
                    vector=[0] * vector_store.dimension,  # Dummy vector
                    top_k=5,
                    include_metadata=True
                )
                
                if sample.matches:
                    print("\nSample Vectors:")
                    for i, match in enumerate(sample.matches):
                        print(f"\nVector {i+1}:")
                        print(f"ID: {match.id}")
                        print(f"Score: {match.score}")
                        print(f"Metadata: {match.metadata}")
                else:
                    print("No vectors found in the index.")
                    
            except Exception as e:
                logger.error(f"Error listing vectors: {e}", exc_info=True)
                
        elif choice == "2":
            doc_id = input("Enter the document ID to search for: ").strip()
            try:
                # Get a query embedding for better search
                query_embedding = await vector_store._get_embeddings([doc_id])
                if not query_embedding:
                    print("Failed to generate query embedding")
                    continue
                    
                # Search by document ID using metadata filter and query embedding
                result = vector_store.index.query(
                    vector=query_embedding[0],
                    filter={"document_id": doc_id},
                    top_k=100,  # Get all chunks
                    include_metadata=True
                )
                
                if result.matches:
                    print(f"\nFound {len(result.matches)} chunks for document {doc_id}:")
                    for i, match in enumerate(result.matches):
                        print(f"\nChunk {i+1}:")
                        print(f"ID: {match.id}")
                        print(f"Score: {match.score}")
                        print(f"Chunk Index: {match.metadata.get('chunk_index')}")
                        print(f"Text Snippet: {match.metadata.get('text_snippet')}")
                        print(f"Metadata: {match.metadata}")
                else:
                    print(f"No chunks found for document ID: {doc_id}")
                    
            except Exception as e:
                logger.error(f"Error searching by document ID: {e}", exc_info=True)
                
        elif choice == "3":
            chunk_id = input("Enter the chunk ID to search for: ").strip()
            try:
                # Get a query embedding for better search
                query_embedding = await vector_store._get_embeddings([chunk_id])
                if not query_embedding:
                    print("Failed to generate query embedding")
                    continue
                    
                # Search by chunk ID using query embedding
                result = vector_store.index.query(
                    vector=query_embedding[0],
                    filter={"chunk_id": chunk_id},
                    top_k=1,
                    include_metadata=True
                )
                
                if result.matches:
                    match = result.matches[0]
                    print(f"\nFound chunk with ID: {chunk_id}")
                    print(f"Score: {match.score}")
                    print(f"Metadata: {match.metadata}")
                    print(f"Text Snippet: {match.metadata.get('text_snippet')}")
                else:
                    print(f"No chunk found with ID: {chunk_id}")
                    
            except Exception as e:
                logger.error(f"Error searching by chunk ID: {e}", exc_info=True)
                
        elif choice == "4":
            query = input("Enter your search query: ").strip()
            try:
                # Perform semantic search
                search_results, needs_grok = await vector_store.query_knowledge_base(
                    query=query,
                    n_results=3
                )
                
                if search_results:
                    print(f"\nFound {len(search_results)} results:")
                    for i, result in enumerate(search_results):
                        print(f"\nResult {i+1}:")
                        print(f"ID: {result.id}")
                        print(f"Document ID: {result.metadata.get('document_id')}")
                        print(f"Score: {result.scores['vector_similarity']}")
                        print(f"Content: {result.content[:200]}...")
                        print(f"Metadata: {result.metadata}")
                else:
                    print("No results found.")
                    
            except Exception as e:
                logger.error(f"Error performing semantic search: {e}", exc_info=True)
                
        elif choice == "5":
            print("Exiting...")
            break
            
        else:
            print("Invalid choice. Please enter 1, 2, 3, 4, or 5.")

if __name__ == "__main__":
    asyncio.run(test_pinecone_search()) 