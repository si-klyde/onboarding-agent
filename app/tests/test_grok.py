"""Test script for Grok API client."""

import asyncio
import os
import sys
from pathlib import Path
import logging
import json

# Configure logging
logging.basicConfig(level=logging.INFO)

# Add the parent directory to the Python path
sys.path.append(str(Path(__file__).parent.parent.parent))

from app.utils.grok_client import GrokClient

async def test_grok_interactive():
    """Interactive test for Grok client."""
    try:
        # Print environment info
        print("\nEnvironment Information:")
        print(f"GROK_API_KEY: {'Set' if os.getenv('GROK_API_KEY') else 'Not Set'}")
        print(f"GROK_API_URL: {os.getenv('GROK_API_URL', 'default')}")
        print(f"GROK_MODEL: {os.getenv('GROK_MODEL', 'default')}")
        print("-" * 50)
        
        # Initialize client
        grok_client = GrokClient()
        
        print("\n=== Grok API Interactive Test ===")
        print("Type 'exit' to quit")
        print("Type 'stream' to toggle streaming mode")
        print("Type 'context' to add context")
        print("Type 'clear' to clear context")
        print("Type 'raw' to toggle raw output")
        print("================================\n")
        
        streaming = False
        context = None
        raw_output = False
        
        while True:
            try:
                # Get user input
                query = input("\nEnter your query: ").strip()
                
                if query.lower() == 'exit':
                    break
                elif query.lower() == 'stream':
                    streaming = not streaming
                    print(f"Streaming mode: {'ON' if streaming else 'OFF'}")
                    continue
                elif query.lower() == 'context':
                    print("\nEnter context (JSON format):")
                    try:
                        context_input = input()
                        context = eval(context_input)  # Safe for testing
                        print("Context added successfully")
                    except Exception as e:
                        print(f"Error parsing context: {e}")
                        context = None
                    continue
                elif query.lower() == 'clear':
                    context = None
                    print("Context cleared")
                    continue
                elif query.lower() == 'raw':
                    raw_output = not raw_output
                    print(f"Raw output mode: {'ON' if raw_output else 'OFF'}")
                    continue
                
                if not query:
                    continue
                
                # Process query
                print("\nProcessing query...")
                response = await grok_client.query(
                    query=query,
                    context=context,
                    stream=streaming
                )
                
                if not streaming:
                    print("\nResponse:")
                    print("-" * 50)
                    if raw_output:
                        print(json.dumps(response, indent=2))
                    else:
                        print(response["text"])
                    print("-" * 50)
                
            except KeyboardInterrupt:
                print("\nInterrupted by user")
                break
            except Exception as e:
                print(f"\nError: {str(e)}")
                continue
                
    except Exception as e:
        print(f"Fatal error: {str(e)}")
        sys.exit(1)

def main():
    """Main entry point for the test suite."""
    try:
        # Check for API key
        if not os.getenv('GROK_API_KEY'):
            print("Error: GROK_API_KEY environment variable is not set")
            print("Please set it in your .env file")
            sys.exit(1)
            
        # Run the interactive test
        asyncio.run(test_grok_interactive())
        
    except KeyboardInterrupt:
        print("\nTest suite terminated by user")
    except Exception as e:
        print(f"Fatal error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main() 