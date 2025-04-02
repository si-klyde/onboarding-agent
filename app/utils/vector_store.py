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
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
import re

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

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
    is_relevant: bool

class VectorStore:
    """Handles vector database operations for knowledge base using OpenAI embeddings."""
    
    # Scoring thresholds
    DEFAULT_RELEVANCE_THRESHOLD = 0.6  # Minimum hybrid score to consider a result relevant
    INITIAL_VECTOR_THRESHOLD = 0.3     # Initial vector similarity threshold for Pinecone query
    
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
        
        # Initialize text processing tools
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text.
        
        Args:
            text: Text to clean
            
        Returns:
            Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
        
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract and process keywords from text using NLP techniques.
        
        Args:
            text: Text to extract keywords from
            
        Returns:
            List of processed keywords
        """
        try:
            # Clean and normalize text
            cleaned_text = self._clean_text(text)
            
            # Tokenize text
            tokens = word_tokenize(cleaned_text)
            
            # Remove stopwords and short words
            tokens = [token for token in tokens 
                     if token not in self.stop_words 
                     and len(token) > 2]
            
            # Stem and lemmatize tokens
            processed_tokens = []
            for token in tokens:
                # Get stem and lemma
                stem = self.stemmer.stem(token)
                lemma = self.lemmatizer.lemmatize(token)
                
                # Use the shorter form between stem and lemma
                processed_token = stem if len(stem) < len(lemma) else lemma
                processed_tokens.append(processed_token)
            
            # Remove duplicates and sort
            unique_tokens = sorted(list(set(processed_tokens)))
            
            logger.debug(f"Extracted keywords: {unique_tokens}")
            return unique_tokens
            
        except Exception as e:
            logger.error(f"Error extracting keywords: {str(e)}")
            # Fallback to basic keyword extraction
        words = text.lower().split()
        stop_words = {'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i', 'it', 'for', 'not', 'on', 'with', 'he', 'as', 'you', 'do', 'at'}
        keywords = [word for word in words if word not in stop_words and len(word) > 2]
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
            
    def _combine_for_embedding(self, content: str, query: Optional[str] = None) -> str:
        """Combine content and query for embedding in a structured way.
        
        Args:
            content: The main content text
            query: Optional query that generated this content
            
        Returns:
            Combined text for embedding
        """
        if query:
            return f"Query: {query}\nContent: {content}"
        return content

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
            
            # Structure minimal metadata for hybrid search
            doc_metadata = {
                "content": content,          # Store content for retrieval
                "keywords": keywords,        # Keywords for hybrid search
                "query": query              # Original query for reference
            }
            
            # Combine content and query for embedding
            combined_text = self._combine_for_embedding(content, query)
            
            # Get embedding for the combined text
            embeddings = await self._get_embeddings([combined_text])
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
            
    async def hybrid_search(self, 
                          query: str, 
                          n_results: int = 3,
                          metadata_filter: Optional[Dict[str, Any]] = None,
                          min_score: float = DEFAULT_RELEVANCE_THRESHOLD) -> List[Dict[str, Any]]:
        """Perform hybrid search using both vector similarity and keyword matching.
        
        Args:
            query: Search query text
            n_results: Number of results to return
            metadata_filter: Optional metadata filter
            min_score: Minimum hybrid score threshold (default: 0.6)
            
        Returns:
            List of search results with content, metadata, and scores
        """
        try:
            logger.info(f"Starting hybrid search for query: {query}")
            
            # Extract and process query keywords using the same pipeline as document keywords
            query_keywords = set(self._extract_keywords(query))
            logger.info(f"Processed query keywords: {query_keywords}")
            
            # Create a query-only embedding structure
            query_for_embedding = self._combine_for_embedding(query)
            
            # Get embedding for the query
            embeddings = await self._get_embeddings([query_for_embedding])
            if not embeddings:
                logger.error("Failed to generate embeddings for query")
                return []
            query_embedding = embeddings[0]
            
            # Perform vector search with lower initial threshold
            search_params = {
                "vector": query_embedding,
                "top_k": n_results * 3,  # Get more results for reranking
                "include_metadata": True,
                "score_threshold": self.INITIAL_VECTOR_THRESHOLD  # Lower initial threshold to catch more potential matches
            }
            
            # Only add filter if it's not None and not empty
            if metadata_filter and any(metadata_filter.values()):
                search_params["filter"] = metadata_filter
                logger.info(f"Using metadata filter: {metadata_filter}")
            else:
                logger.info("No metadata filter applied")
                
            logger.info(f"Pinecone search parameters: {search_params}")
                
            results = self.index.query(**search_params)
            
            if not results.matches:
                logger.info("No matches found in vector search")
                return []
                
            logger.info(f"Found {len(results.matches)} initial matches")
            
            # Process and rerank results
            hybrid_results = []
            seen_ids = set()  # Track unique IDs
            
            for i, match in enumerate(results.matches):
                logger.info(f"\nProcessing match {i+1}:")
                logger.info(f"Vector score: {match.score}")
                logger.info(f"ID: {match.id}")
                
                # Get document content and metadata
                content = match.metadata.get("content", "")
                original_query = match.metadata.get("query", "")
                
                # Use the match ID for deduplication
                if match.id in seen_ids:
                    logger.info(f"Skipping - already have document {match.id}")
                    continue
                seen_ids.add(match.id)
                
                # Get document keywords and process them the same way
                doc_keywords = set(self._extract_keywords(content))
                keyword_matches = query_keywords.intersection(doc_keywords)
                
                # More lenient keyword scoring
                keyword_score = 0
                if query_keywords:
                    # Calculate partial matches
                    partial_matches = sum(
                        any(kw in doc_kw.lower() for doc_kw in doc_keywords)
                        for kw in query_keywords
                    )
                    exact_matches = len(keyword_matches)
                    
                    # Combine exact and partial matches
                    total_matches = exact_matches + (0.5 * (partial_matches - exact_matches))
                    keyword_score = total_matches / len(query_keywords) if query_keywords else 0
                
                logger.info(f"Document keywords: {doc_keywords}")
                logger.info(f"Matched keywords: {keyword_matches}")
                logger.info(f"Keyword score: {keyword_score}")
                logger.info(f"Original query: {original_query}")
                
                # Calculate hybrid score with more weight on vector similarity
                hybrid_score = (0.8 * match.score) + (0.2 * keyword_score)
                is_relevant = hybrid_score >= min_score
                
                logger.info(f"\nScore Summary:")
                logger.info(f"Vector score: {match.score:.3f} (weight=0.8)")
                logger.info(f"Keyword score: {keyword_score:.3f} (weight=0.2)")
                logger.info(f"Final hybrid score: {hybrid_score:.3f}")
                logger.info(f"Threshold: {min_score}")
                logger.info(f"Is relevant: {is_relevant}")
                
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
                    "source": "knowledge_base",
                    "is_relevant": is_relevant
                }
                hybrid_results.append(result)
            
            # Sort by hybrid score and return top n_results
            hybrid_results.sort(key=lambda x: x["scores"]["hybrid"], reverse=True)
            logger.info(f"\nReturning {len(hybrid_results[:n_results])} results")
            
            return hybrid_results[:n_results]
            
        except Exception as e:
            logger.error(f"Error in hybrid search: {str(e)}", exc_info=True)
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
                                 metadata_filter: Optional[Dict[str, Any]] = None) -> tuple[List[SearchResult], bool]:
        """Query knowledge base and determine if Grok API call is needed.
        
        Args:
            query: Search query
            n_results: Number of results to return
            metadata_filter: Optional metadata filter
            
        Returns:
            Tuple of (search results, needs_grok_call)
        """
        try:
            logger.info(f"\n=== Knowledge Base Query ===")
            logger.info(f"Query: {query}")
            logger.info(f"Parameters: n_results={n_results}, threshold={self.DEFAULT_RELEVANCE_THRESHOLD}")
            if metadata_filter:
                logger.info(f"Metadata filter: {metadata_filter}")
            
            # Perform hybrid search
            results = await self.hybrid_search(
                query=query,
                n_results=n_results,
                metadata_filter=metadata_filter
            )
            
            logger.info(f"\nHybrid search returned {len(results)} results")
            
            # Convert to SearchResult objects
            search_results = []
            for i, result in enumerate(results):
                search_result = SearchResult(
                    content=result["content"],
                    metadata=result["metadata"],
                    scores=result["scores"],
                    matched_keywords=result["matched_keywords"],
                    source=result["source"],
                    is_relevant=result["is_relevant"]  # Use relevance directly from hybrid search
                )
                search_results.append(search_result)
                
                # Log each result's details
                logger.info(f"\nResult {i+1} details:")
                logger.info(f"Content preview: {result['content'][:100]}...")
                logger.info(f"Vector score: {result['scores']['vector']:.3f}")
                logger.info(f"Keyword score: {result['scores']['keyword']:.3f}")
                logger.info(f"Hybrid score: {result['scores']['hybrid']:.3f}")
                logger.info(f"Is relevant: {result['is_relevant']} (hybrid_score={result['scores']['hybrid']:.3f} >= threshold={self.DEFAULT_RELEVANCE_THRESHOLD})")
                logger.info(f"Matched keywords: {result['matched_keywords']}")
            
            # Determine if Grok call is needed based on having any relevant results
            has_relevant_results = any(r.is_relevant for r in search_results)
            logger.info(f"\nRelevance Summary:")
            logger.info(f"Has relevant results: {has_relevant_results}")
            if has_relevant_results:
                relevant_scores = [r.scores["hybrid"] for r in search_results if r.is_relevant]
                logger.info(f"Relevant result scores: {relevant_scores}")
            
            needs_grok = not has_relevant_results
            logger.info(f"Final decision - needs Grok call: {needs_grok}")
            logger.info("=" * 30 + "\n")
            
            return search_results, needs_grok
            
        except Exception as e:
            logger.error(f"Error querying knowledge base: {str(e)}", exc_info=True)
            return [], True

    async def get_similar_queries(self,
                               query: str,
                               n_results: int = 3) -> List[Dict[str, Any]]:
        """Find similar previous queries to avoid duplicate Grok calls.
        
        Args:
            query: Current query
            n_results: Number of similar queries to return
            
        Returns:
            List of similar queries with their Grok responses
        """
        try:
            # Perform hybrid search using default threshold
            results = await self.hybrid_search(
                query=query,
                n_results=n_results
            )
            
            # Format results to include original queries
            similar_queries = []
            for result in results:
                if result["is_relevant"]:  # Only include relevant results
                    similar_queries.append({
                        "original_query": result["metadata"].get("query", ""),
                        "response": result["content"],
                        "score": result["scores"]["hybrid"]
                    })
            
            return similar_queries
            
        except Exception as e:
            logger.error(f"Error finding similar queries: {str(e)}")
            return [] 