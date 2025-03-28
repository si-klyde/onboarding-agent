#!/usr/bin/env python3
import asyncio
import argparse
from pathlib import Path
import logging
from typing import Optional, List
import yaml
import json

from app.knowledge.knowledge_base import KnowledgeBase

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

async def load_knowledge(kb: KnowledgeBase) -> None:
    """Load all knowledge files into the vector store."""
    logger.info("Loading knowledge files...")
    await kb.load_knowledge_files()
    logger.info("Knowledge files loaded successfully")

async def add_knowledge_file(
    kb: KnowledgeBase,
    file_path: str,
    category: str = "general",
    metadata: Optional[dict] = None
) -> None:
    """Add a new knowledge file to the knowledge base."""
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return

        content = file_path.read_text(encoding='utf-8')
        success = await kb.add_knowledge_file(
            content=content,
            filename=file_path.name,
            category=category,
            metadata=metadata
        )
        
        if success:
            logger.info(f"Successfully added knowledge file: {file_path}")
        else:
            logger.error(f"Failed to add knowledge file: {file_path}")
            
    except Exception as e:
        logger.error(f"Error adding knowledge file: {str(e)}")

async def search_knowledge(
    kb: KnowledgeBase,
    query: str,
    n_results: int = 3,
    category: Optional[str] = None
) -> None:
    """Search the knowledge base."""
    logger.info(f"Searching for: {query}")
    results = await kb.search_knowledge(query, n_results, category)
    
    for i, result in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(f"Content: {result['content']}")
        print(f"Metadata: {result['metadata']}")
        print(f"Score: {result['score']}")

def main():
    parser = argparse.ArgumentParser(description="Manage knowledge base")
    parser.add_argument(
        "--action",
        choices=["load", "add", "search"],
        required=True,
        help="Action to perform"
    )
    parser.add_argument(
        "--file",
        help="File path for add action"
    )
    parser.add_argument(
        "--category",
        default="general",
        help="Category for the knowledge"
    )
    parser.add_argument(
        "--query",
        help="Search query"
    )
    parser.add_argument(
        "--results",
        type=int,
        default=3,
        help="Number of search results to return"
    )
    parser.add_argument(
        "--metadata",
        help="JSON string of additional metadata"
    )

    args = parser.parse_args()
    
    # Initialize knowledge base
    kb = KnowledgeBase()
    
    # Parse metadata if provided
    metadata = None
    if args.metadata:
        try:
            metadata = json.loads(args.metadata)
        except json.JSONDecodeError:
            logger.error("Invalid metadata JSON")
            return

    async def run():
        if args.action == "load":
            await load_knowledge(kb)
        elif args.action == "add":
            if not args.file:
                logger.error("File path is required for add action")
                return
            await add_knowledge_file(kb, args.file, args.category, metadata)
        elif args.action == "search":
            if not args.query:
                logger.error("Search query is required for search action")
                return
            await search_knowledge(kb, args.query, args.results, args.category)

    asyncio.run(run())

if __name__ == "__main__":
    main() 