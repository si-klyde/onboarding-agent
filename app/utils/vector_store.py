"""Vector store for knowledge base integration using Pinecone with OpenAI embeddings."""

import os
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime
import json
from dotenv import load_dotenv
from openai import OpenAI
from dataclasses import dataclass
from pinecone import Pinecone
import hashlib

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

@dataclass
class SearchResult:
    """Represents a search result with its relevance scores."""
    content: str
    metadata: Dict[str, Any]
    scores: Dict[str, float]
    matched_keywords: List[str]
    source: str
    is_relevant: bool = False

class VectorStore:
    """Handles vector database operations for knowledge base using OpenAI embeddings."""
    
    def __init__(self):
        """Initialize the vector store with Pinecone and OpenAI embeddings."""
        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        # Initialize Pinecone with v6.x syntax
        self.pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
        
        # Get index
        self.index_name = os.getenv('PINECONE_INDEX_NAME', 'onboarding-knowledge')
        self.dimension = 1536  # OpenAI text-embedding-3-small dimension
        
        # Get or create index
        available_indexes = self.pc.list_indexes()
        if self.index_name not in [index.name for index in available_indexes]:
            logger.error(f"Index '{self.index_name}' not found. Please create it first.")
            raise ValueError(f"Index '{self.index_name}' not found")
            
        self.index = self.pc.Index(self.index_name)
        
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
            records = []
            for i, chunk in enumerate(chunks):
                chunk_id = f"{document_id}_chunk_{i}"
                
                # Get embedding for the chunk
                embeddings = await self._get_embeddings([chunk])
                if not embeddings:
                    logger.error(f"Failed to generate embedding for chunk {i}")
                    continue
                embedding = embeddings[0]  # Get the first (and only) embedding
                
                # Extract keywords
                keywords = self._extract_keywords(chunk)
                
                # Prepare metadata
                chunk_metadata = {
                    **metadata,
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "content": chunk,
                    "keywords": keywords
                }
                
                # Prepare record in Pinecone v6.x format
                record = {
                    "id": chunk_id,  # Changed from _id to id
                    "values": embedding,
                    "metadata": chunk_metadata
                }
                records.append(record)
            
            # Upsert records in batches
            batch_size = 100
            for i in range(0, len(records), batch_size):
                batch = records[i:i + batch_size]
                self.index.upsert(vectors=batch)
            
            logger.info(f"Upserted document {document_id} with {len(chunks)} chunks")
            return document_id
            
        except Exception as e:
            logger.error(f"Error upserting document: {str(e)}")
            raise
            
    async def hybrid_search(self, 
                          query: str, 
                          n_results: int = 3,
                          metadata_filter: Optional[Dict[str, Any]] = None,
                          min_score: float = 0.7) -> List[Dict[str, Any]]:
        """Perform hybrid search using both vector similarity and keyword matching.
        
        Args:
            query: Search query text
            n_results: Number of results to return
            metadata_filter: Optional metadata filter
            min_score: Minimum relevance score threshold
            
        Returns:
            List of search results with content, metadata, and scores
        """
        try:
            # Extract keywords from query for later use
            query_keywords = set(self._extract_keywords(query))
            
            # Get embedding for the query
            embeddings = await self._get_embeddings([query])
            if not embeddings:
                logger.error("Failed to generate embeddings for query")
                return []
            query_embedding = embeddings[0]
            
            # Perform vector search
            search_params = {
                "vector": query_embedding,
                "top_k": n_results * 3,  # Get more results for reranking
                "include_metadata": True
            }
            
            # Only add filter if it's not None
            if metadata_filter is not None:
                # Convert any "topics" filter to "topic"
                if "topics" in metadata_filter:
                    metadata_filter["topic"] = metadata_filter.pop("topics")
                search_params["filter"] = metadata_filter
                
            # Log search parameters for debugging
            logger.debug(f"Search parameters: {search_params}")
                
            results = self.index.query(**search_params)
            
            if not results.matches:
                logger.info("No matches found in vector search")
                return []
            
            # Process and rerank results using both vector similarity and keyword matching
            hybrid_results = []
            seen_documents = set()  # Track unique documents
            
            for match in results.matches:
                # Skip if score is below threshold
                if match.score < min_score:
                    continue
                    
                # Get document content and metadata
                content = match.metadata.get("content", "")
                doc_id = match.metadata.get("document_id")
                
                # Skip if we already have a chunk from this document
                if doc_id in seen_documents:
                    continue
                seen_documents.add(doc_id)
                
                # Calculate keyword match score
                doc_keywords = set(match.metadata.get("keywords", []))
                keyword_matches = query_keywords.intersection(doc_keywords)
                keyword_score = len(keyword_matches) / max(len(query_keywords), 1)
                
                # Calculate hybrid score (combine vector and keyword scores)
                # Weight: 70% vector similarity, 30% keyword matching
                hybrid_score = (0.7 * match.score) + (0.3 * keyword_score)
                
                # Create result object with detailed match information
                result = {
                    "content": content,
                    "metadata": {
                        k: v for k, v in match.metadata.items()
                        if k not in ["content", "keywords"]  # Exclude content and keywords from metadata
                    },
                    "scores": {
                        "vector": round(match.score, 3),
                        "keyword": round(keyword_score, 3),
                        "hybrid": round(hybrid_score, 3)
                    },
                    "matched_keywords": list(keyword_matches),
                    "source": "knowledge_base"
                }
                hybrid_results.append(result)
            
            # Sort by hybrid score and return top n_results
            hybrid_results.sort(key=lambda x: x["scores"]["hybrid"], reverse=True)
            return hybrid_results[:n_results]
            
        except Exception as e:
            logger.error(f"Error in hybrid search: {str(e)}")
            return []
        
    async def _get_embeddings(self, texts: List[str]) -> Optional[List[List[float]]]:
        """Get embeddings for a list of texts using OpenAI's API.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            Optional[List[List[float]]]: List of embeddings or None if error
        """
        try:
            # Create embeddings synchronously since OpenAI client handles async internally
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=texts,
                encoding_format="float"
            )
            # Extract embeddings from response
            return [embedding.embedding for embedding in response.data]
        except Exception as e:
            logger.error(f"Error getting embeddings: {str(e)}")
            return None
            
    async def delete_document(self, document_id: str) -> bool:
        """Delete a document and all its chunks from the knowledge base.
        
        Args:
            document_id: ID of the document to delete
            
        Returns:
            bool: True if deletion was successful
        """
        try:
            # Delete all chunks associated with the document
            self.index.delete(
                filter={"document_id": document_id}
            )
            logger.info(f"Deleted document {document_id} from knowledge base")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting document from knowledge base: {str(e)}")
            return False

    async def query_knowledge_base(self,
                                 query: str,
                                 n_results: int = 3,
                                 min_score: float = 0.7,
                                 metadata_filter: Optional[Dict[str, Any]] = None) -> tuple[List[SearchResult], bool]:
        """Query knowledge base and determine if Grok API call is needed.
        
        Args:
            query: Search query
            n_results: Number of results to return
            min_score: Minimum hybrid score threshold
            metadata_filter: Optional metadata filter
            
        Returns:
            Tuple of (search results, needs_grok_call)
        """
        try:
            # Perform hybrid search
            results = await self.hybrid_search(
                query=query,
                n_results=n_results,
                metadata_filter=metadata_filter,
                min_score=min_score
            )
            
            # Convert to SearchResult objects
            search_results = []
            for result in results:
                search_result = SearchResult(
                    content=result["content"],
                    metadata=result["metadata"],
                    scores=result["scores"],
                    matched_keywords=result["matched_keywords"],
                    source=result["source"],
                    is_relevant=result["scores"]["hybrid"] >= min_score
                )
                search_results.append(search_result)
            
            # Determine if Grok call is needed
            needs_grok = len(search_results) == 0 or not any(r.is_relevant for r in search_results)
            
            return search_results, needs_grok
            
        except Exception as e:
            logger.error(f"Error querying knowledge base: {str(e)}")
            return [], True

    async def upsert_grok_response(self, 
                                 query: str, 
                                 response: Dict[str, Any],
                                 metadata: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """Upsert a Grok response with structured metadata for hybrid search.
        
        Args:
            query: Original query
            response: Grok API response
            metadata: Additional metadata to store
            
        Returns:
            Optional[str]: Document ID if successful, None otherwise
        """
        try:
            # Generate a deterministic document ID
            doc_id = f"grok_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
            
            # Extract text content from response
            content = response.get("text", "")
            if not content:
                logger.error("No text content in Grok response")
                return None
                
            # Extract keywords for hybrid search
            keywords = self._extract_keywords(content)
            
            # Get topic from response metadata or use default
            topic = response.get("metadata", {}).get("topic", "general")
            if isinstance(topic, list):
                topic = topic[0] if topic else "general"
            
            # Structure metadata for hybrid search
            doc_metadata = {
                "content": content,          # Store content for retrieval
                "keywords": keywords,        # Keywords for hybrid search
                "topic": topic,             # Topic from Grok response
                "source": "grok_api",       # Source identifier
                "type": "knowledge",        # Type of content
                "query": query,             # Original query for reference
                "timestamp": datetime.utcnow().isoformat()  # Timestamp as string
            }
            
            # Add any additional metadata, ensuring all values are primitive types
            if metadata:
                for key, value in metadata.items():
                    if isinstance(value, (str, int, float, bool)):
                        doc_metadata[key] = value
                    elif isinstance(value, list):
                        # Convert list items to strings
                        doc_metadata[key] = [str(item) for item in value]
                    else:
                        # Convert complex objects to string representation
                        doc_metadata[key] = str(value)
            
            # Get embedding for the response text
            embeddings = await self._get_embeddings([content])
            if not embeddings:
                logger.error("Failed to generate embeddings for Grok response")
                return None
            embedding = embeddings[0]
            
            # Prepare record in Pinecone v6.x format
            record = {
                "id": doc_id,
                "values": embedding,
                "metadata": doc_metadata
            }
            
            # Log the metadata for debugging
            logger.debug(f"Upserting with metadata: {doc_metadata}")
            
            # Upsert the record
            self.index.upsert(vectors=[record])
            
            logger.info(f"Successfully upserted Grok response with ID: {doc_id}")
            return doc_id
            
        except Exception as e:
            logger.error(f"Error upserting Grok response: {str(e)}")
            return None

    async def get_similar_queries(self,
                               query: str,
                               n_results: int = 3,
                               min_score: float = 0.7) -> List[Dict[str, Any]]:
        """Find similar previous queries to avoid duplicate Grok calls.
        
        Args:
            query: Current query
            n_results: Number of similar queries to return
            min_score: Minimum similarity score
            
        Returns:
            List of similar queries with their Grok responses
        """
        try:
            # Search only among Grok responses
            metadata_filter = {"type": "grok_response"}
            results = await self.hybrid_search(
                query=query,
                n_results=n_results,
                metadata_filter=metadata_filter,
                min_score=min_score
            )
            
            # Format results to include original queries
            similar_queries = []
            for result in results:
                similar_queries.append({
                    "original_query": result["metadata"].get("query", ""),
                    "response": result["content"],
                    "timestamp": result["metadata"].get("timestamp", ""),
                    "score": result["scores"]["hybrid"]
                })
            
            return similar_queries
            
        except Exception as e:
            logger.error(f"Error finding similar queries: {str(e)}")
            return [] 