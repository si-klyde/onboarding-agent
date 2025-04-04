"""Grok API client for making API calls to Grok."""

import os
import logging
from typing import Dict, Any, Optional
import aiohttp
import json

# Assume config is loaded where this client is instantiated or use direct os.getenv
# Using direct getenv here for simplicity in this standalone module
from .. import config # Relative import for config
from ..prompts.grok import GROK_PROMPTS # Relative import for prompts

logger = logging.getLogger(__name__)

class GrokClient:
    """Client for making API calls to Grok."""
    
    def __init__(self):
        """Initialize the Grok client."""
        self.api_key = config.GROK_API_KEY
        self.api_url = os.getenv('GROK_API_URL', 'https://api.x.ai/v1') # Keep API URL flexible via env
        self.model = config.GROK_MODEL
        
        if not self.api_key:
            logger.error("GROK_API_KEY not found in configuration.")
            # Raise or handle appropriately in calling code
            raise ValueError("GROK_API_KEY configuration is missing")
            
        logger.info(f"GrokClient initialized. Model: {self.model}, URL: {self.api_url}")
            
    async def query(self, 
                   query: str,
                   context: Optional[Dict[str, Any]] = None,
                   temperature: float = 0.7,
                   max_tokens: int = 1000,
                   stream: bool = False) -> Optional[Dict[str, Any]]:
        """Make a query to the Grok API and return structured response for upsert.
        
        Returns:
            Dict containing 'text' and 'metadata' suitable for vector_store.upsert_grok_response, or None on failure.
        """
        if not self.api_key:
            logger.error("Cannot query Grok: API key missing.")
            return None
            
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            messages = [
                {"role": "system", "content": GROK_PROMPTS["structured_response"]}
            ]
            if context:
                messages.append({"role": "system", "content": f"Additional context: {json.dumps(context)}"})
            messages.append({"role": "user", "content": query})
            
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": stream
            }
            
            logger.info(f"Sending request to Grok. Model: {self.model}, Query: {query[:50]}...")
            
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{self.api_url}/chat/completions", headers=headers, json=payload) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        logger.error(f"Grok API error ({response.status}): {error_text}")
                        return None # Return None on API error
                    
                    if stream:
                        logger.warning("Streaming mode requested but not supported for structured Grok responses.")
                        
                    result = await response.json()
                    response_text = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                    
                    if not response_text:
                         logger.error("Grok API returned empty response content.")
                         return None
                         
                    try:
                        structured_response = json.loads(response_text)
                        if not all(k in structured_response for k in ["answer", "topics", "keywords"]):
                            raise ValueError("Response missing required fields")
                        
                        logger.info("Successfully received and parsed structured response from Grok.")
                        # Prepare data in the format expected by vector_store.upsert_grok_response
                        return {
                            "text": structured_response["answer"],
                            "metadata": {
                                "source": "grok_api",
                                "model": self.model,
                                "query": query, # Include original query
                                "topics": structured_response["topics"],
                                "keywords": structured_response["keywords"]
                                # Add other relevant metadata if needed
                            }
                        }
                    except (json.JSONDecodeError, ValueError) as e:
                        logger.warning(f"Failed to parse structured response from Grok: {e}. Using raw response.")
                        # Fallback: Return raw text with basic metadata
                        return {
                            "text": response_text,
                            "metadata": {
                                "source": "grok_api",
                                "model": self.model,
                                "query": query,
                                "topics": ["general"],
                                "keywords": [] 
                            }
                        }
                    
        except aiohttp.ClientError as e:
             logger.error(f"Network error querying Grok API: {e}")
             return None
        except Exception as e:
            logger.error(f"Unexpected error querying Grok API: {e}", exc_info=True)
            return None

print("GrokClient defined.") 