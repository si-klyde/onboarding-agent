"""Test script for Pinecone vector database operations."""

import os
import asyncio
from dotenv import load_dotenv
from pinecone import Pinecone  # Updated import
from openai import OpenAI
import logging
import json
import sys

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def validate_environment() -> bool:
    """Validate required environment variables."""
    required_vars = {
        'PINECONE_API_KEY': os.getenv('PINECONE_API_KEY'),
        'OPENAI_API_KEY': os.getenv('OPENAI_API_KEY')
    }
    
    missing_vars = [var for var, value in required_vars.items() if not value]
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {', '.join(missing_vars)}")
        logger.error("Please check your .env file and ensure all required variables are set.")
        return False
    
    # Debug credentials (safely)
    api_key = required_vars['PINECONE_API_KEY']
    masked_key = f"{api_key[:8]}...{api_key[-8:]}" if api_key else "None"
    logger.info(f"Using Pinecone API Key: {masked_key}")
    
    return True

class PineconeTester:
    def __init__(self):
        """Initialize Pinecone and OpenAI clients."""
        try:
            # Initialize OpenAI client
            self.openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
            
            # Initialize Pinecone with new v6.x syntax
            self.pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
            
            # List all available indexes
            logger.info("Fetching available indexes...")
            available_indexes = self.pc.list_indexes()
            logger.info(f"Available indexes: {available_indexes}")
            
            # Get index
            self.index_name = os.getenv('PINECONE_INDEX_NAME', 'onboarding-knowledge')
            if self.index_name not in [index.name for index in available_indexes]:
                logger.error(f"Index '{self.index_name}' not found. Please verify:")
                logger.error("1. The API key is correct and has access to the index")
                logger.error("2. The index name is exactly 'onboarding-knowledge'")
                raise ValueError(f"Index '{self.index_name}' not found in available indexes")
            
            self.index = self.pc.Index(self.index_name)
            logger.info(f"Successfully connected to index: {self.index_name}")
            
        except Exception as e:
            logger.error(f"Initialization error: {str(e)}")
            raise
            
    async def get_embedding(self, text: str) -> list:
        """Get embedding for a text using OpenAI API."""
        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=text,
                encoding_format="float"
            )
            embedding = response.data[0].embedding
            
            # Validate embedding dimension matches index
            if len(embedding) != 1536:  # Your index dimension from the screenshot
                raise ValueError(f"Embedding dimension {len(embedding)} does not match index dimension 1536")
                
            return embedding
        except Exception as e:
            logger.error(f"Error getting embedding: {str(e)}")
            raise
            
    async def test_connection(self) -> bool:
        """Test connection to Pinecone."""
        try:
            # View stats for the index
            stats = self.index.describe_index_stats()
            # Convert stats to a dictionary before JSON serialization
            stats_dict = {
                "total_vector_count": stats.total_vector_count,
                "dimension": stats.dimension,
                "index_fullness": stats.index_fullness,
                "namespaces": {ns: {"vector_count": details.vector_count} for ns, details in stats.namespaces.items()}
            }
            logger.info(f"Index stats: {json.dumps(stats_dict, indent=2)}")
            return True
            
        except Exception as e:
            logger.error(f"Connection test failed: {str(e)}")
            return False
            
    async def test_upsert(self, test_documents: list) -> bool:
        """Test document upsert operation."""
        try:
            # Prepare vectors for upsert
            vectors = []
            for doc in test_documents:
                # Get embedding
                embedding = await self.get_embedding(doc['content'])
                
                # Add content to metadata for retrieval
                metadata = {**doc['metadata'], 'content': doc['content']}
                
                # Prepare vector
                vector = (
                    doc['id'],
                    embedding,
                    metadata
                )
                vectors.append(vector)
            
            # Upsert vectors
            self.index.upsert(vectors=vectors)
            logger.info(f"Successfully upserted {len(vectors)} documents")
            
            # Wait for the upserted vectors to be indexed
            await asyncio.sleep(10)
            
            # View stats to confirm upsert
            stats = self.index.describe_index_stats()
            stats_dict = {
                "total_vector_count": stats.total_vector_count,
                "dimension": stats.dimension,
                "index_fullness": stats.index_fullness,
                "namespaces": {ns: {"vector_count": details.vector_count} for ns, details in stats.namespaces.items()}
            }
            logger.info(f"Updated index stats: {json.dumps(stats_dict, indent=2)}")
            return True
            
        except Exception as e:
            logger.error(f"Upsert test failed: {str(e)}")
            return False
            
    async def test_query(self, query: str, top_k: int = 3) -> list:
        """Test query operation."""
        try:
            # Get query embedding
            query_embedding = await self.get_embedding(query)
            
            # Query index
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )
            
            # Format and print results
            formatted_results = []
            for match in results.matches:
                result = {
                    "id": match.id,
                    "score": round(match.score, 2),
                    "content": match.metadata.get('content', ''),
                    "category": match.metadata.get('category', '')
                }
                formatted_results.append(result)
                logger.info(
                    f"id: {result['id']}, "
                    f"score: {result['score']}, "
                    f"content: {result['content']}, "
                    f"category: {result['category']}"
                )
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Query test failed: {str(e)}")
            return []

async def main():
    """Main test function."""
    # Validate environment first
    if not validate_environment():
        sys.exit(1)
    
    tester = PineconeTester()
    
    # Test connection
    logger.info("Testing Pinecone connection...")
    if not await tester.test_connection():
        logger.error("Connection test failed")
        return
    
    # Test documents
    test_documents = [
        {
            "id": "doc1",
            "content": "Growgami is a company focused on helping startups scale their operations efficiently.",
            "metadata": {
                "type": "company_info",
                "category": "general",
                "source": "test"
            }
        },
        {
            "id": "doc2",
            "content": "Our onboarding process helps new clients understand our services and get started quickly.",
            "metadata": {
                "type": "process_info",
                "category": "onboarding",
                "source": "test"
            }
        },
        {
            "id": "doc3",
            "content": "We provide technical consulting and development services to help businesses grow.",
            "metadata": {
                "type": "service_info",
                "category": "services",
                "source": "test"
            }
        }
    ]
    
    # Test upsert
    logger.info("Testing document upsert...")
    if not await tester.test_upsert(test_documents):
        logger.error("Upsert test failed")
        return
    
    # Test query
    logger.info("Testing query operation...")
    query = "What services does Growgami provide?"
    results = await tester.test_query(query)
    
    if not results:
        logger.error("Query test failed")
        return
    
    logger.info("All tests completed successfully!")

if __name__ == "__main__":
    asyncio.run(main()) 