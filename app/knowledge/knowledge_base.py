"""Knowledge base manager for handling knowledge files and vector store integration."""

import os
from typing import List, Dict, Any, Optional
import logging
from pathlib import Path
import json
import yaml
from datetime import datetime
import hashlib

from ..utils.vector_store import VectorStore
from ..utils.grok_client import GrokClient

logger = logging.getLogger(__name__)

class KnowledgeBase:
    """Manages knowledge files and their integration with vector store."""
    
    def __init__(self, knowledge_dir: str = "app/knowledge"):
        """Initialize the knowledge base manager.
        
        Args:
            knowledge_dir: Directory containing knowledge files
        """
        self.knowledge_dir = Path(knowledge_dir)
        self.vector_store = VectorStore()
        self.grok_client = GrokClient()
        self._ensure_knowledge_dir()
        
    def _ensure_knowledge_dir(self):
        """Ensure the knowledge directory exists."""
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        
    async def load_knowledge_files(self):
        """Load all knowledge files from the knowledge directory."""
        try:
            # Clear existing documents from vector store
            self.vector_store.vector_collection.delete(where={})
            self.vector_store.keyword_collection.delete(where={})
            
            # Load all files from knowledge directory
            for file_path in self.knowledge_dir.glob("**/*"):
                if file_path.is_file() and file_path.suffix in ['.txt', '.md', '.json', '.yaml', '.yml']:
                    await self._process_knowledge_file(file_path)
                    
            logger.info("Knowledge base loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading knowledge files: {str(e)}")
            raise
            
    async def _process_knowledge_file(self, file_path: Path):
        """Process a single knowledge file and add it to the vector store.
        
        Args:
            file_path: Path to the knowledge file
        """
        try:
            # Read file content based on extension
            content = self._read_file_content(file_path)
            if not content:
                return
                
            # Generate metadata
            metadata = {
                "source": str(file_path),
                "file_type": file_path.suffix,
                "last_modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat(),
                "category": str(file_path.parent.relative_to(self.knowledge_dir))
            }
            
            # Add to vector store using upsert
            await self.vector_store.upsert_document(
                content=content,
                metadata=metadata,
                document_id=f"kb_{file_path.stem}",
                chunk_size=1000,  # Configurable chunk size
                overlap=100       # Configurable overlap
            )
            
            logger.info(f"Processed knowledge file: {file_path}")
            
        except Exception as e:
            logger.error(f"Error processing knowledge file {file_path}: {str(e)}")
            
    def _read_file_content(self, file_path: Path) -> Optional[str]:
        """Read content from a knowledge file based on its type.
        
        Args:
            file_path: Path to the knowledge file
            
        Returns:
            str: File content or None if error
        """
        try:
            if file_path.suffix in ['.txt', '.md']:
                return file_path.read_text(encoding='utf-8')
            elif file_path.suffix == '.json':
                data = json.loads(file_path.read_text(encoding='utf-8'))
                return self._format_json_content(data)
            elif file_path.suffix in ['.yaml', '.yml']:
                data = yaml.safe_load(file_path.read_text(encoding='utf-8'))
                return self._format_yaml_content(data)
            else:
                logger.warning(f"Unsupported file type: {file_path.suffix}")
                return None
                
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {str(e)}")
            return None
            
    def _format_json_content(self, data: Dict[str, Any]) -> str:
        """Format JSON data into a readable string.
        
        Args:
            data: JSON data to format
            
        Returns:
            str: Formatted content
        """
        if isinstance(data, dict):
            return "\n".join(f"{k}: {v}" for k, v in data.items())
        elif isinstance(data, list):
            return "\n".join(str(item) for item in data)
        else:
            return str(data)
            
    def _format_yaml_content(self, data: Dict[str, Any]) -> str:
        """Format YAML data into a readable string.
        
        Args:
            data: YAML data to format
            
        Returns:
            str: Formatted content
        """
        return self._format_json_content(data)
        
    async def search_knowledge(self, 
                             query: str, 
                             n_results: int = 3,
                             category: Optional[str] = None,
                             vector_weight: float = 0.7) -> List[Dict[str, Any]]:
        """Search the knowledge base using hybrid search.
        
        Args:
            query: Search query
            n_results: Number of results to return
            category: Optional category filter
            vector_weight: Weight for vector similarity (0-1)
            
        Returns:
            List of relevant documents with combined scores
        """
        metadata_filter = {"category": category} if category else None
        return await self.vector_store.hybrid_search(
            query=query,
            n_results=n_results,
            metadata_filter=metadata_filter,
            vector_weight=vector_weight
        )
        
    async def add_knowledge_file(self, 
                               content: str, 
                               filename: str,
                               category: str = "general",
                               metadata: Optional[Dict[str, Any]] = None,
                               chunk_size: int = 1000,
                               overlap: int = 100) -> bool:
        """Add a new knowledge file with hybrid search support.
        
        Args:
            content: File content
            filename: Name of the file
            category: Category for the knowledge
            metadata: Additional metadata
            chunk_size: Size of text chunks
            overlap: Overlap between chunks
            
        Returns:
            bool: True if successful
        """
        try:
            # Create category directory if needed
            category_dir = self.knowledge_dir / category
            category_dir.mkdir(parents=True, exist_ok=True)
            
            # Save file
            file_path = category_dir / filename
            file_path.write_text(content, encoding='utf-8')
            
            # Add to vector store with hybrid support
            doc_metadata = {
                "source": str(file_path),
                "file_type": file_path.suffix,
                "category": category,
                **(metadata or {})
            }
            
            await self.vector_store.upsert_document(
                content=content,
                metadata=doc_metadata,
                document_id=f"kb_{file_path.stem}",
                chunk_size=chunk_size,
                overlap=overlap
            )
            
            logger.info(f"Added knowledge file: {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding knowledge file: {str(e)}")
            return False 

    def _generate_grok_id(self, query: str, response: str) -> str:
        """Generate a unique ID for a Grok query-response pair.
        
        Args:
            query: The original query
            response: The Grok response
            
        Returns:
            str: Unique ID
        """
        # Create a hash of query and response
        content = f"{query}:{response}".encode('utf-8')
        return f"grok_{hashlib.md5(content).hexdigest()}"
        
    async def store_grok_response(self,
                                query: str,
                                response: str,
                                metadata: Optional[Dict[str, Any]] = None) -> str:
        """Store a Grok API query response in the knowledge base.
        
        Args:
            query: The original query to Grok
            response: The response from Grok
            metadata: Additional metadata about the query/response
            
        Returns:
            str: Document ID
        """
        try:
            # Generate unique ID for this query-response pair
            document_id = self._generate_grok_id(query, response)
            
            # Prepare content with query and response
            content = f"Query: {query}\n\nResponse: {response}"
            
            # Prepare metadata
            doc_metadata = {
                "source": "grok_api",
                "query": query,
                "timestamp": datetime.utcnow().isoformat(),
                "category": "grok_responses",
                **(metadata or {})
            }
            
            # Store in vector store
            await self.vector_store.upsert_document(
                content=content,
                metadata=doc_metadata,
                document_id=document_id,
                chunk_size=1000,  # Smaller chunks for API responses
                overlap=50        # Less overlap for API responses
            )
            
            logger.info(f"Stored Grok response for query: {query[:50]}...")
            return document_id
            
        except Exception as e:
            logger.error(f"Error storing Grok response: {str(e)}")
            raise
            
    async def get_grok_response(self, query: str) -> Optional[Dict[str, Any]]:
        """Retrieve a previously stored Grok response for a query.
        
        Args:
            query: The original query
            
        Returns:
            Optional[Dict[str, Any]]: Stored response if found
        """
        try:
            # Search for the query in stored responses using correct ChromaDB syntax
            results = await self.vector_store.hybrid_search(
                query=query,
                n_results=1,
                metadata_filter={
                    "$and": [
                        {"source": "grok_api"},
                        {"category": "grok_responses"}
                    ]
                },
                vector_weight=0.8  # Higher weight for semantic similarity
            )
            
            if results and results[0]["score"] > 0.8:  # High confidence threshold
                return results[0]
            return None
            
        except Exception as e:
            logger.error(f"Error retrieving Grok response: {str(e)}")
            return None
            
    async def should_query_grok(self, query: str) -> bool:
        """Determine if we should query Grok for this query.
        
        Args:
            query: The query to check
            
        Returns:
            bool: True if we should query Grok
        """
        try:
            # Check if we have a recent, high-quality response
            results = await self.vector_store.hybrid_search(
                query=query,
                n_results=1,
                metadata_filter={
                    "$and": [
                        {"source": "grok_api"},
                        {"category": "grok_responses"}
                    ]
                }
            )
            
            if not results:
                return True
                
            # Check if the stored response is recent (within last 24 hours)
            stored_time = datetime.fromisoformat(results[0]["metadata"]["timestamp"])
            age_hours = (datetime.utcnow() - stored_time).total_seconds() / 3600
            
            # Query Grok if:
            # 1. Response is older than 24 hours
            # 2. Response has low confidence score
            return age_hours > 24 or results[0]["score"] < 0.7
            
        except Exception as e:
            logger.error(f"Error checking Grok query necessity: {str(e)}")
            return True  # Query Grok on error
            
    async def get_or_query_grok(self, 
                               query: str,
                               context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Get stored response or query Grok if needed.
        
        Args:
            query: The query to process
            context: Optional context for the query
            
        Returns:
            Dict[str, Any]: Response data
        """
        try:
            # Check if we should query Grok
            if await self.should_query_grok(query):
                # Query Grok
                response = await self.grok_client.query(
                    query=query,
                    context=context,
                    temperature=0.7,
                    max_tokens=1000
                )
                
                # Store the response
                await self.store_grok_response(
                    query=query,
                    response=response,
                    metadata={
                        "fresh": True,
                        "context": context
                    }
                )
                
                return {
                    "content": response,
                    "source": "grok_api",
                    "fresh": True
                }
            else:
                # Get stored response
                stored = await self.get_grok_response(query)
                if stored:
                    return {
                        "content": stored["content"],
                        "source": "knowledge_base",
                        "fresh": False,
                        "score": stored["score"]
                    }
                    
            # Fallback to querying Grok
            response = await self.grok_client.query(
                query=query,
                context=context,
                temperature=0.7,
                max_tokens=1000
            )
            await self.store_grok_response(query, response)
            return {
                "content": response,
                "source": "grok_api",
                "fresh": True
            }
            
        except Exception as e:
            logger.error(f"Error in get_or_query_grok: {str(e)}")
            # Fallback to direct Grok query
            response = await self.grok_client.query(
                query=query,
                context=context,
                temperature=0.7,
                max_tokens=1000
            )
            return {
                "content": response,
                "source": "grok_api",
                "fresh": True
            } 