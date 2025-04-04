# src/openai/query_refinement.py
import logging
from typing import Optional

from .client import get_openai_client
from .. import config
from ..core.context_builder import ContextBuilder

logger = logging.getLogger(__name__)

async def create_first_principle_query(
    context_builder: ContextBuilder,
    last_user_message: str
) -> Optional[str]:
    """Refines the user's message into a concise, context-independent query.

    Args:
        context_builder: ContextBuilder with loaded context.
        last_user_message: The user's latest message text.

    Returns:
        A refined query string suitable for knowledge base search, or None if no topic is found.
    """
    client = get_openai_client()
    if not client:
        logger.error("OpenAI client not available for query refinement.")
        return last_user_message # Fallback to original message

    conversation_history = context_builder.get_conversation_history_prompt()

    system_prompt = (
        f"You are a highly skilled query refinement assistant. Your task is to distill the 'User\'s Latest Message' down to its **core subject** or **fundamental question**, creating a concise, self-contained search query suitable for retrieving relevant information from a knowledge base (vector DB, Grok). Use the 'Conversation History' only for context to understand references.\n\n"
        f"Conversation History (for context):\n---\n{conversation_history}\n---\n"
        f"User's Latest Message:\n---\n{last_user_message}\n---\n\n"
        f"**Refinement Process (Apply First Principles):**\n"
        f"1.  **Identify Core Topic/Question:** What is the absolute fundamental subject or information the user is talking about or asking for in their *latest message*? Ignore conversational filler.\n"
        f"2.  **Decontextualize:** Remove pronouns (like 'it', 'that', 'its'), filler words, politeness phrases, and references that only make sense within the immediate conversational turn (e.g., 'like you said', 'the thing we discussed'). The output query MUST stand alone and be understandable without the history.\n"
        f"3.  **Extract Keywords/Concepts:** Identify the essential nouns, named entities (people, places, technologies), and technical terms related to the core topic.\n"
        f"4.  **Formulate Query:** Combine the core concepts/keywords into a concise search phrase or a direct question if appropriate. Prioritize nouns and key terms. Aim for maximum clarity and searchability.\n\n"
        f"**Examples:**\n"
        f"*   User: 'cool, tell me more about that substrate stuff' -> Refined: 'Substrate blockchain framework overview'\n"
        f"*   User: 'how does staking work on Polkadot?' -> Refined: 'Polkadot staking mechanism explanation'\n"
        f"*   User: 'I\'m interested in Arbitrum' -> Refined: 'Arbitrum layer 2 scaling solution'\n"
        f"*   User: 'yeah that sounds interesting' -> Refined: 'None'\n"
        f"*   User: 'what about its security?' (Assuming history discussed Arbitrum) -> Refined: 'Arbitrum security features'\n\n"
        f"**Output:** Respond ONLY with the refined search query string. If the message is purely conversational with no discernible topic or question after analysis, respond ONLY with the word 'None'."
    )

    try:
        logger.info("Requesting OpenAI query refinement.")
        logger.debug(f"Query refinement prompt:\n{system_prompt}")

        response = await client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt}
            ],
            temperature=0.1, # Lower temp for more focused refinement
            max_tokens=80, # Adjusted slightly
            n=1,
            stop=None
        )

        refined_query = response.choices[0].message.content.strip()
        
        # Handle potential 'None' response from LLM
        if refined_query.lower() == 'none':
            logger.info("Query refinement resulted in 'None' (no topic found).")
            return None # Return actual None type
        elif refined_query:
            logger.info(f"Refined query: '{refined_query}'")
            return refined_query
        else:
            logger.warning("OpenAI returned empty response for query refinement. Using original message.")
            return last_user_message # Fallback

    except Exception as e:
        logger.error(f"Error during OpenAI query refinement: {e}", exc_info=True)
        return last_user_message # Fallback on error

print("Query refinement function defined.") 