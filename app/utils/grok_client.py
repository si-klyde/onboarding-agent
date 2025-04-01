"""Grok API client for making API calls to Grok."""

import os
import logging
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv
import aiohttp
import json
from datetime import datetime
from ..prompts.grok import GROK_PROMPTS

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)

class GrokClient:
    """Client for making API calls to Grok."""
    
    def __init__(self):
        """Initialize the Grok client."""
        self.api_key = os.getenv('GROK_API_KEY')
        self.api_url = os.getenv('GROK_API_URL', 'https://api.x.ai/v1')
        self.model = os.getenv('GROK_MODEL', 'grok-2-1212')
        
        if not self.api_key:
            raise ValueError("GROK_API_KEY environment variable is not set")
            
        # Debug logging
        logger.info(f"Environment variables loaded:")
        logger.info(f"GROK_MODEL from env: {os.getenv('GROK_MODEL')}")
        logger.info(f"Model being used: {self.model}")
            
    async def query(self, 
                   query: str,
                   context: Optional[Dict[str, Any]] = None,
                   temperature: float = 0.7,
                   max_tokens: int = 1000,
                   stream: bool = False) -> Dict[str, Any]:
        """Make a query to the Grok API.
        
        Args:
            query: The query to send to Grok
            context: Optional context for the query
            temperature: Temperature for response generation
            max_tokens: Maximum tokens in response
            stream: Whether to stream the response
            
        Returns:
            Dict[str, Any]: Structured response with answer, topics, and keywords
        """
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            # Prepare messages array with prompt from prompts module
            messages = [
                {
                    "role": "system",
                    "content": GROK_PROMPTS["structured_response"]
                }
            ]
            
            # Add context if provided
            if context:
                messages.append({
                    "role": "system",
                    "content": f"Additional context: {json.dumps(context)}"
                })
                
            # Add the actual query
            messages.append({
                "role": "user",
                "content": query
            })
            
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": stream
            }
            
            # Debug logging
            logger.info(f"Request payload:")
            logger.info(f"Model: {payload['model']}")
            logger.info(f"URL: {self.api_url}/chat/completions")
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.api_url}/chat/completions",
                    headers=headers,
                    json=payload
                ) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        logger.error(f"Grok API error: {error_text}")
                        raise Exception(f"Grok API error: {response.status}")
                    
                    if stream:
                        # Streaming not supported for structured responses
                        logger.warning("Streaming mode not supported for structured responses")
                        stream = False
                        
                    # Get the response
                    result = await response.json()
                    response_text = result["choices"][0]["message"]["content"]
                    
                    try:
                        # Parse the structured response
                        structured_response = json.loads(response_text)
                        
                        # Validate response structure
                        if not all(k in structured_response for k in ["answer", "topics", "keywords"]):
                            raise ValueError("Response missing required fields")
                        
                        # Structure the response for vector storage
                        return {
                            "id": f"grok_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(query)}",
                            "text": structured_response["answer"],
                            "metadata": {
                                "source": "grok_api",
                                "model": self.model,
                                "topics": structured_response["topics"],
                                "type": "knowledge",
                                "keywords": structured_response["keywords"]
                            }
                        }
                    except (json.JSONDecodeError, ValueError) as e:
                        # Fallback if response is not proper JSON or missing fields
                        logger.warning(f"Failed to parse structured response: {str(e)}")
                        return {
                            "id": f"grok_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(query)}",
                            "text": response_text,
                            "metadata": {
                                "source": "grok_api",
                                "model": self.model,
                                "topics": ["general"],
                                "type": "knowledge",
                                "keywords": []
                            }
                        }
                    
        except Exception as e:
            logger.error(f"Error querying Grok API: {str(e)}")
            raise

    def _extract_topics(self, text: str, query: str) -> List[str]:
        """Extract topics from text and query.
        
        Args:
            text: Response text to extract topics from
            query: Original query that may contain topic hints
            
        Returns:
            List of topics
        """
        # Common blockchain/crypto topics
        topic_keywords = {
            'polkadot': ['polkadot', 'dot', 'kusama', 'parachain', 'substrate'],
            'blockchain': ['blockchain', 'crypto', 'cryptocurrency', 'web3', 'defi'],
            'development': ['development', 'coding', 'programming', 'developer', 'technical'],
            'governance': ['governance', 'voting', 'proposal', 'dao'],
            'tokenomics': ['token', 'economics', 'staking', 'rewards', 'inflation'],
            'security': ['security', 'encryption', 'privacy', 'protection'],
            'infrastructure': ['infrastructure', 'network', 'protocol', 'architecture']
        }
        
        # Combine text and query for topic extraction
        combined_text = f"{text.lower()} {query.lower()}"
        
        # Find matching topics
        found_topics = set()
        for topic, keywords in topic_keywords.items():
            if any(keyword in combined_text for keyword in keywords):
                found_topics.add(topic)
        
        # Always include at least one topic
        if not found_topics:
            found_topics.add('general')
            
        return sorted(list(found_topics))

    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text for hybrid search.
        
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