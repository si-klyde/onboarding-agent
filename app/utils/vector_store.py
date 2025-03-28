"""Vector store for knowledge base integration using ChromaDB with OpenAI embeddings."""

import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime
import os
from dotenv import load_dotenv
from openai import OpenAI
import re
from dataclasses import dataclass
from typing import List, Optional

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    """Represents a chunk of text with its metadata and embeddings."""
    content: str
    chunk_id: str
    document_id: str
    metadata: Dict[str, Any]
    embedding: Optional[List[float]] = None
    keywords: List[str] = None

class VectorStore:
    """Handles vector database operations for knowledge base using OpenAI embeddings."""
    
    def __init__(self):
        """Initialize the vector store with ChromaDB and OpenAI embeddings."""
        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        # Initialize ChromaDB with optimized settings
        self.client = chromadb.PersistentClient(
            path=os.getenv("CHROMA_DB_PATH", "./data/chroma_db"),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
                is_persistent=True
            )
        )
        
        # Create collections for different search types
        self.vector_collection = self.client.get_or_create_collection(
            name="vector_knowledge_base",
            metadata={
                "hnsw:space": "cosine",
                "hnsw:construction_ef": 100,
                "hnsw:search_ef": 50,
                "hnsw:M": 16
            }
        )
        
        self.keyword_collection = self.client.get_or_create_collection(
            name="keyword_knowledge_base",
            metadata={
                "hnsw:space": "cosine",
                "hnsw:construction_ef": 100,
                "hnsw:search_ef": 50,
                "hnsw:M": 16
            }
        )
        
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text using basic NLP techniques.
        
        Args:
            text: Text to extract keywords from
            
        Returns:
            List of keywords
        """
        # Convert to lowercase and split into words
        words = text.lower().split()
        
        # Remove common words and short words
        stop_words = {'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i', 'it', 'for', 'not', 'on', 'with', 'he', 'as', 'you', 'do', 'at'}
        keywords = [word for word in words if word not in stop_words and len(word) > 2]
        
        # Remove duplicates and sort
        return sorted(list(set(keywords)))
        
    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
        """Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            chunk_size: Size of each chunk
            overlap: Number of characters to overlap between chunks
            
        Returns:
            List of text chunks
        """
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            if end > text_length:
                end = text_length
                
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - overlap
            
        return chunks
        
    async def upsert_document(self, 
                            content: str, 
                            metadata: Dict[str, Any],
                            document_id: Optional[str] = None,
                            chunk_size: int = 1000,
                            overlap: int = 100) -> str:
        """Upsert a document with both vector and keyword search support.
        
        Args:
            content: Document content
            metadata: Document metadata
            document_id: Optional document ID
            chunk_size: Size of text chunks
            overlap: Overlap between chunks
            
        Returns:
            str: Document ID
        """
        try:
            # Generate document ID if not provided
            if not document_id:
                document_id = f"doc_{datetime.utcnow().timestamp()}"
            
            # Split content into chunks
            chunks = self._chunk_text(content, chunk_size, overlap)
            
            # Process each chunk
            for i, chunk in enumerate(chunks):
                chunk_id = f"{document_id}_chunk_{i}"
                
                # Extract keywords
                keywords = self._get_embeddings([chunk])[0]
                
                # Create chunk object
                chunk_obj = DocumentChunk(
                    content=chunk,
                    chunk_id=chunk_id,
                    document_id=document_id,
                    metadata={
                        **metadata,
                        "chunk_index": i,
                        "total_chunks": len(chunks)
                    },
                    keywords=keywords
                )
                
                # Add to vector collection
                self.vector_collection.upsert(
                    documents=[chunk_obj.content],
                    metadatas=[chunk_obj.metadata],
                    ids=[chunk_obj.chunk_id],
                    embeddings=[chunk_obj.embedding]
                )
                
                # Add to keyword collection
                self.keyword_collection.upsert(
                    documents=[chunk_obj.content],
                    metadatas=[chunk_obj.metadata],
                    ids=[chunk_obj.chunk_id],
                    embeddings=[chunk_obj.keywords]
                )
            
            logger.info(f"Upserted document {document_id} with {len(chunks)} chunks")
            return document_id
            
        except Exception as e:
            logger.error(f"Error upserting document: {str(e)}")
            raise
            
    async def hybrid_search(self, 
                          query: str, 
                          n_results: int = 3,
                          metadata_filter: Optional[Dict[str, Any]] = None,
                          vector_weight: float = 0.7) -> List[Dict[str, Any]]:
        """Perform hybrid search using both vector and keyword similarity.
        
        Args:
            query: Search query
            n_results: Number of results to return
            metadata_filter: Optional metadata filter
            vector_weight: Weight for vector similarity (0-1)
            
        Returns:
            List of documents with combined scores
        """
        try:
            # Get vector search results
            vector_results = self.vector_collection.query(
                query_texts=[query],
                n_results=n_results,
                where=metadata_filter
            )
            
            # Get keyword search results
            keyword_results = self.keyword_collection.query(
                query_texts=[query],
                n_results=n_results,
                where=metadata_filter
            )
            
            # Combine results
            combined_results = []
            for i in range(len(vector_results['documents'][0])):
                vector_score = 1 - vector_results['distances'][0][i]
                keyword_score = 1 - keyword_results['distances'][0][i]
                
                combined_score = (vector_score * vector_weight) + (keyword_score * (1 - vector_weight))
                
                combined_results.append({
                    "content": vector_results['documents'][0][i],
                    "metadata": vector_results['metadatas'][0][i],
                    "score": combined_score,
                    "vector_score": vector_score,
                    "keyword_score": keyword_score
                })
            
            # Sort by combined score
            combined_results.sort(key=lambda x: x["score"], reverse=True)
            return combined_results[:n_results]
            
        except Exception as e:
            logger.error(f"Error in hybrid search: {str(e)}")
            return []
        
    async def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for a list of texts using OpenAI's API.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embeddings
        """
        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",  # Using the latest embedding model
                input=texts,
                encoding_format="float"
            )
            return [embedding.embedding for embedding in response.data]
        except Exception as e:
            logger.error(f"Error getting embeddings: {str(e)}")
            raise
        
    async def add_document(self, 
                          content: str, 
                          metadata: Dict[str, Any],
                          document_id: Optional[str] = None) -> str:
        """Add a document to the knowledge base.
        
        Args:
            content: The text content of the document
            metadata: Additional metadata about the document
            document_id: Optional custom ID for the document
            
        Returns:
            str: The ID of the added document
        """
        try:
            # Generate document ID if not provided
            if not document_id:
                document_id = f"doc_{datetime.utcnow().timestamp()}"
            
            # Get embedding for the content
            embedding = await self._get_embeddings([content])
            
            # Add document to collection with embedding
            self.vector_collection.add(
                documents=[content],
                metadatas=[metadata],
                ids=[document_id],
                embeddings=embedding
            )
            
            logger.info(f"Added document {document_id} to knowledge base")
            return document_id
            
        except Exception as e:
            logger.error(f"Error adding document to knowledge base: {str(e)}")
            raise
            
    async def search(self, 
                    query: str, 
                    n_results: int = 3,
                    metadata_filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search the knowledge base for relevant documents.
        
        Args:
            query: The search query
            n_results: Number of results to return
            metadata_filter: Optional metadata filter
            
        Returns:
            List of documents with their metadata and scores
        """
        try:
            # Get embedding for the query
            query_embedding = await self._get_embeddings([query])
            
            # Perform search with embedding
            results = self.vector_collection.query(
                query_embeddings=query_embedding,
                n_results=n_results,
                where=metadata_filter
            )
            
            # Format results
            documents = []
            for i in range(len(results['documents'][0])):
                documents.append({
                    "content": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i],
                    "score": results['distances'][0][i],
                    "source": "knowledge_base"
                })
            
            return documents
            
        except Exception as e:
            logger.error(f"Error searching knowledge base: {str(e)}")
            return []
            
    async def update_document(self, 
                            document_id: str, 
                            content: Optional[str] = None,
                            metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Update an existing document in the knowledge base.
        
        Args:
            document_id: ID of the document to update
            content: New content (optional)
            metadata: New metadata (optional)
            
        Returns:
            bool: True if update was successful
        """
        try:
            # Get existing document
            existing = self.vector_collection.get(ids=[document_id])
            if not existing:
                return False
                
            # Prepare update
            update_data = {}
            if content is not None:
                update_data["documents"] = [content]
                # Get new embedding if content is updated
                update_data["embeddings"] = await self._get_embeddings([content])
            if metadata is not None:
                update_data["metadatas"] = [metadata]
                
            # Perform update
            self.vector_collection.update(
                ids=[document_id],
                **update_data
            )
            
            logger.info(f"Updated document {document_id} in knowledge base")
            return True
            
        except Exception as e:
            logger.error(f"Error updating document in knowledge base: {str(e)}")
            return False
            
    async def delete_document(self, document_id: str) -> bool:
        """Delete a document from the knowledge base.
        
        Args:
            document_id: ID of the document to delete
            
        Returns:
            bool: True if deletion was successful
        """
        try:
            self.vector_collection.delete(ids=[document_id])
            logger.info(f"Deleted document {document_id} from knowledge base")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting document from knowledge base: {str(e)}")
            return False 