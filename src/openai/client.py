import logging
from openai import AsyncOpenAI

from .. import config

logger = logging.getLogger(__name__)

# Initialize the Async OpenAI client
if not config.OPENAI_API_KEY:
    logger.error("OpenAI API Key not configured.")
    # Depending on requirements, you might raise an error or handle this differently
    # raise ValueError("OpenAI API Key is required but not set.")
    client = None
else:
    try:
        client = AsyncOpenAI(
            api_key=config.OPENAI_API_KEY
        )
        logger.info("Async OpenAI client initialized.")
    except Exception as e:
        logger.error(f"Failed to initialize OpenAI client: {e}", exc_info=True)
        client = None

def get_openai_client() -> AsyncOpenAI | None:
    """Returns the initialized Async OpenAI client."""
    return client

# Example usage (can be removed or kept for testing)
async def test_client():
    aclient = get_openai_client()
    if aclient:
        try:
            # Example: List models (requires appropriate permissions)
            # models = await aclient.models.list()
            # print("Available models:", models)
            print("OpenAI client is ready.")
        except Exception as e:
            print(f"Error testing OpenAI client: {e}")
    else:
        print("OpenAI client is not available.")

# if __name__ == "__main__":
#     import asyncio
#     asyncio.run(test_client()) 