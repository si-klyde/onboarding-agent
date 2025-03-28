"""Knowledge base manager for handling knowledge files and vector store integration."""

import os
from typing import List, Dict, Any, Optional
import logging
from pathlib import Path
import json
import yaml
from datetime import datetime
import hashlib

from ..utils.grok_client import GrokClient

logger = logging.getLogger(__name__)

class KnowledgeBase:
    """Manages knowledge files and their integration with Grok."""
    
    def __init__(self, knowledge_dir: str = "app/knowledge"):
        """Initialize the knowledge base manager.
        
        Args:
            knowledge_dir: Directory containing knowledge files
        """
        self.knowledge_dir = Path(knowledge_dir)
        self.grok_client = GrokClient()
        self._ensure_knowledge_dir()
        
    def _ensure_knowledge_dir(self):
        """Ensure the knowledge directory exists."""
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        
    async def load_knowledge_files(self):
        """Load all knowledge files from the knowledge directory."""
        try:
            # Load all files from knowledge directory
            for file_path in self.knowledge_dir.glob("**/*"):
                if file_path.is_file() and file_path.suffix in ['.txt', '.md', '.json', '.yaml', '.yml']:
                    await self._process_knowledge_file(file_path)
                    
            logger.info("Knowledge base loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading knowledge files: {str(e)}")
            raise
            
    async def _process_knowledge_file(self, file_path: Path):
        """Process a single knowledge file.
        
        Args:
            file_path: Path to the knowledge file
        """
        try:
            # Read file content based on extension
            content = self._read_file_content(file_path)
            if not content:
                return
                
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
                             category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search the knowledge base using Grok.
        
        Args:
            query: Search query
            n_results: Number of results to return
            category: Optional category filter
            
        Returns:
            List of relevant documents
        """
        try:
            # Query Grok directly
            response = await self.grok_client.query(
                query=query,
                context={"category": category} if category else None,
                temperature=0.7,
                max_tokens=1000
            )
            
            return [response] if response else []
            
        except Exception as e:
            logger.error(f"Error searching knowledge base: {str(e)}")
            return []
            
    async def add_knowledge_file(self, 
                               content: str, 
                               filename: str,
                               category: str = "general",
                               metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Add a new knowledge file.
        
        Args:
            content: File content
            filename: Name of the file
            category: Category for the knowledge
            metadata: Additional metadata
            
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
            
            logger.info(f"Added knowledge file: {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding knowledge file: {str(e)}")
            return False 