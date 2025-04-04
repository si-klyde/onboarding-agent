"""Vector store for knowledge base integration using Pinecone with OpenAI embeddings."""

import os
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime
import json
import hashlib
import re
from dataclasses import dataclass

# Use NLTK for keyword extraction
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# OpenAI and Pinecone clients
from openai import OpenAI, AsyncOpenAI # Use AsyncOpenAI for embedding
from pinecone import Pinecone

# Project config
from .. import config # Relative import

# Define logger
logger = logging.getLogger(__name__)

@dataclass
class SearchResult:
    """Represents a search result with its relevance scores."""
    id: str
    content: str
    metadata: Dict[str, Any]
    scores: Dict[str, float]
    matched_keywords: Optional[List[str]] = None # Optional now
    source: str = "knowledge_base"
    is_relevant: bool = False

class VectorStore:
    """Handles vector database operations for knowledge base using OpenAI embeddings."""
    
    DEFAULT_RELEVANCE_THRESHOLD = config.SEMANTIC_SIMILARITY_THRESHOLD
    INITIAL_VECTOR_THRESHOLD = 0.3     
    
    def __init__(self):
        """Initialize the vector store with Pinecone and OpenAI embeddings."""
        # Check essential config
        if not config.OPENAI_API_KEY or not config.PINECONE_API_KEY or not config.PINECONE_INDEX_NAME:
            err_msg = "Missing required configuration for VectorStore (OpenAI Key, Pinecone Key, Pinecone Index Name)."
            logger.error(err_msg)
            raise ValueError(err_msg)
            
        # Use AsyncOpenAI for embedding generation
        self.openai_client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)
        self.pc = Pinecone(api_key=config.PINECONE_API_KEY)
        self.index_name = config.PINECONE_INDEX_NAME
        self.dimension = 1536  # OpenAI text-embedding-3-small
        
        available_indexes = [index.name for index in self.pc.list_indexes()]
        if self.index_name not in available_indexes:
            # Let's handle index creation if it doesn't exist, requires server-side mode usually
            # For now, we will error out as Pinecone free tier doesn't allow dynamic creation easily
            # Consider adding creation logic if using a paid/serverless Pinecone environment
            err_msg = f"Pinecone index '{self.index_name}' not found in environment '{config.PINECONE_ENVIRONMENT}'. Please create it manually or adjust configuration."
            logger.error(err_msg)
            raise ValueError(err_msg)
            
        self.index = self.pc.Index(self.index_name)
        logger.info(f"VectorStore initialized. Connected to Pinecone index: '{self.index_name}'")
        
        # Initialize text processing tools
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def _clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^a-zA-Z0-9\s\.\-\_]', '', text) # Keep .-_
        text = ' '.join(text.split())
        return text
        
    def _extract_keywords(self, text: str) -> List[str]:
        try:
            cleaned_text = self._clean_text(text)
            tokens = word_tokenize(cleaned_text)
            tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
            processed_tokens = []
            for token in tokens:
                stem = self.stemmer.stem(token)
                lemma = self.lemmatizer.lemmatize(token)
                processed_tokens.append(stem if len(stem) < len(lemma) else lemma)
            unique_tokens = sorted(list(set(processed_tokens)))
            logger.debug(f"Extracted keywords: {unique_tokens}")
            return unique_tokens
        except Exception as e:
            logger.error(f"Error extracting keywords: {e}", exc_info=True)
            return [] # Return empty list on error
        
    # _chunk_text can remain similar, using text length directly is fine
    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
        # ... (Implementation from provided file is suitable) ...
        chunks = []
        start = 0
        text_length = len(text)
        while start < text_length:
            end = min(start + chunk_size, text_length)
            chunk = text[start:end]
            chunks.append(chunk)
            if end == text_length:
                break
            start += (chunk_size - overlap)
            if start >= end : # Prevent infinite loops with large overlaps
                 start = end # Move to the end if overlap is too large
        return chunks
        
    async def _get_embeddings(self, texts: List[str]) -> Optional[List[List[float]]]:
        """Get embeddings using AsyncOpenAI client."""
        if not texts:
            return []
        try:
            response = await self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=texts,
                encoding_format="float"
            )
            return [embedding.embedding for embedding in response.data]
        except Exception as e:
            logger.error(f"Error getting embeddings from OpenAI: {e}", exc_info=True)
            return None
            
    async def upsert_document_chunks(self, 
                                    content: str, 
                                    metadata: Dict[str, Any],
                                    document_id: Optional[str] = None,
                                    chunk_size: int = 1000,
                                    overlap: int = 100) -> Optional[str]:
        """Chunks, embeds, and upserts document chunks with metadata including keywords."""
        try:
            if not document_id:
                # Generate ID based on content hash for potential deduplication
                m = hashlib.sha256()
                m.update(content.encode('utf-8'))
                document_id = f"doc_{m.hexdigest()[:16]}"
            
            chunks = self._chunk_text(content, chunk_size, overlap)
            if not chunks:
                logger.warning(f"Document {document_id} resulted in no chunks.")
                return None

            embeddings = await self._get_embeddings(chunks)
            if not embeddings or len(embeddings) != len(chunks):
                logger.error(f"Failed to generate embeddings for all chunks of document {document_id}")
                return None

            records_to_upsert = []
            for i, chunk in enumerate(chunks):
                chunk_id = f"{document_id}_chunk_{i}"
                keywords = self._extract_keywords(chunk)
                chunk_metadata = {
                    **metadata,
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "text_snippet": chunk[:200], # Store snippet for context
                    "keywords": keywords # Store keywords for potential filtering/analysis
                    # DO NOT store full 'content' in metadata again
                }
                records_to_upsert.append({
                    "id": chunk_id,
                    "values": embeddings[i],
                    "metadata": chunk_metadata
                })
            
            # Upsert in batches
            batch_size = 100
            for i in range(0, len(records_to_upsert), batch_size):
                batch = records_to_upsert[i:i + batch_size]
                self.index.upsert(vectors=batch)
            
            logger.info(f"Upserted document {document_id} with {len(chunks)} chunks.")
            return document_id
            
        except Exception as e:
            logger.error(f"Error upserting document chunks for {document_id}: {e}", exc_info=True)
            return None

    async def upsert_grok_response(self, 
                                 query: str, 
                                 response_data: Dict[str, Any]) -> Optional[str]:
        """Upserts a structured Grok response (text+metadata) as a single vector."""
        try:
            content = response_data.get("text")
            metadata = response_data.get("metadata", {})
            if not content:
                logger.error("No text content provided in Grok response data for upsert.")
                return None
                
            # Generate a specific ID for this Grok Q&A pair
            qa_id = f"grok_{hashlib.sha256(query.encode('utf-8')).hexdigest()[:16]}"
            
            # Ensure essential metadata from Grok is present
            metadata["query"] = query # Store the original query
            metadata["source"] = "grok_api"
            if "keywords" not in metadata:
                 metadata["keywords"] = self._extract_keywords(content) # Generate if missing
                 
            # Prepare the text for embedding (maybe include query for context)
            # text_to_embed = f"Question: {query}\nAnswer: {content}"
            text_to_embed = content # Let's try embedding only the answer for direct search
            
            embeddings = await self._get_embeddings([text_to_embed])
            if not embeddings:
                logger.error(f"Failed to generate embedding for Grok response (QA ID: {qa_id})")
                return None
                
            # Add full content to metadata for retrieval, but check size
            metadata["full_text"] = content[:20000] # Limit metadata size 
            if len(content) > 20000:
                 logger.warning(f"Grok response content truncated in metadata for QA ID: {qa_id}")
            
            record = {
                "id": qa_id,
                "values": embeddings[0],
                "metadata": metadata
            }
            
            self.index.upsert(vectors=[record])
            logger.info(f"Successfully upserted Grok response with ID: {qa_id}")
            return qa_id
            
        except Exception as e:
            logger.error(f"Error upserting Grok response: {e}", exc_info=True)
            return None
            
    # Hybrid search logic seems complex and might need refinement.
    # Let's simplify for now to focus on vector search result relevance.
    async def query_knowledge_base(
        self,
        query: str, 
        n_results: int = 3,
        metadata_filter: Optional[Dict[str, Any]] = None,
        min_similarity: Optional[float] = None
    ) -> tuple[List[SearchResult], bool]:
        """Queries knowledge base using vector similarity and determines if Grok is needed."""
        
        min_similarity = min_similarity if min_similarity is not None else self.DEFAULT_RELEVANCE_THRESHOLD
        logger.info(f"\n=== Knowledge Base Query ===")
        logger.info(f"Query: '{query[:100]}...'")
        logger.info(f"Parameters: n_results={n_results}, min_similarity={min_similarity}")
        
        needs_grok = True # Default to needing Grok
        search_results = []
        
        try:
            query_embedding = await self._get_embeddings([query])
            if not query_embedding:
                logger.error("Failed to generate query embedding.")
                return [], needs_grok # Return empty, need Grok

            search_params = {
                "vector": query_embedding[0],
                "top_k": n_results,
                "include_metadata": True,
                # "filter": metadata_filter # Add filter if provided and valid
            }
            if metadata_filter:
                 logger.info(f"Applying metadata filter: {metadata_filter}")
                 search_params["filter"] = metadata_filter
                 
            pinecone_results = self.index.query(**search_params)

            if pinecone_results.matches:
                logger.info(f"Found {len(pinecone_results.matches)} potential matches in Pinecone.")
                for i, match in enumerate(pinecone_results.matches):
                    score = match.score
                    is_relevant = score >= min_similarity
                    metadata = match.metadata or {}
                    # Prefer full_text if available, else text_snippet
                    content = metadata.get("full_text", metadata.get("text_snippet", "[Content not found in metadata]"))
                    
                    logger.info(f"\nResult {i+1} (ID: {match.id}): Score={score:.4f}, Relevant={is_relevant}")
                    logger.debug(f"Metadata: {metadata}")
                    
                    result_obj = SearchResult(
                        id=match.id,
                        content=content,
                        metadata={k: v for k, v in metadata.items() if k not in ["full_text", "text_snippet"]}, # Clean metadata
                        scores={"vector_similarity": round(score, 4)},
                        source=metadata.get("source", "pinecone"),
                        is_relevant=is_relevant
                    )
                    search_results.append(result_obj)

                # Check if any of the top results are relevant
                if any(r.is_relevant for r in search_results):
                    needs_grok = False # Found relevant info, no need for Grok
                    logger.info("Found relevant results in knowledge base. Grok call not needed.")
                else:
                    logger.info("No results met the relevance threshold. Grok call likely needed.")
            else:
                logger.info("No matches found in Pinecone.")

        except Exception as e:
            logger.error(f"Error querying vector store: {e}", exc_info=True)
            # Fallback to needing Grok on error
            needs_grok = True 

        logger.info("=" * 30 + "\n")
        return search_results, needs_grok

print("VectorStore class defined.") 