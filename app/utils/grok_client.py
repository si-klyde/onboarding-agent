"""Grok API client for making API calls to Grok."""

import os
import logging
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv
import aiohttp
import json
from datetime import datetime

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
            Dict[str, Any]: Structured response optimized for ChromaDB storage
        """
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            # Prepare messages array
            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful AI assistant powered by Grok."
                }
            ]
            
            # Add context if provided
            if context:
                messages.append({
                    "role": "system",
                    "content": f"Context: {json.dumps(context)}"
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
                        # Handle streaming response
                        full_response = ""
                        async for line in response.content:
                            if line:
                                try:
                                    line = line.decode('utf-8').strip()
                                    if line.startswith('data: '):
                                        data = json.loads(line[6:])
                                        if data.get('choices') and data['choices'][0].get('delta', {}).get('content'):
                                            content = data['choices'][0]['delta']['content']
                                            full_response += content
                                            print(content, end='', flush=True)
                                except json.JSONDecodeError:
                                    continue
                        print()  # New line after streaming
                        response_text = full_response
                    else:
                        # Handle regular response
                        result = await response.json()
                        response_text = result["choices"][0]["message"]["content"]
                    
                    # Structure the response for ChromaDB
                    return {
                        "id": f"grok_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(query)}",
                        "text": response_text,
                        "metadata": {
                            "source": "grok_api",
                            "model": self.model,
                            "query": query,
                            "timestamp": datetime.now().isoformat(),
                            "context": context if context else None
                        }
                    }
                    
        except Exception as e:
            logger.error(f"Error querying Grok API: {str(e)}")
            raise 