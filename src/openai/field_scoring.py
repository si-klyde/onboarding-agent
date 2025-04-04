import logging
import json
from typing import List, Dict, Optional

from .client import get_openai_client
from .. import config
from ..core.context_builder import ContextBuilder
from ..core.onboarding_prompts import ONBOARDING_FIELD_ORDER # Import for validation

logger = logging.getLogger(__name__)

async def score_message_against_fields(
    context_builder: ContextBuilder,
    user_message: str,
    pending_fields: List[str]
) -> Optional[str]: # Return type is now Optional[str] (the field ID or None)
    """Identifies which single onboarding field a user message best answers using OpenAI.

    Args:
        context_builder: An instance of ContextBuilder already built with context.
        user_message: The latest message from the user.
        pending_fields: A list of field IDs that are currently pending.

    Returns:
        The ID of the best matching pending field, or None if no clear match is found
        or if scoring fails.
    """
    if not pending_fields:
        logger.info("No pending fields to score against.")
        return None

    client = get_openai_client()
    if not client:
        logger.error("OpenAI client is not available for field scoring.")
        return None

    # Use the context builder to format the specific prompt for scoring
    scoring_prompt = context_builder.format_prompt_for_scoring(user_message, pending_fields)

    try:
        logger.info(f"Requesting OpenAI field identification for: '{user_message[:50]}...'")
        logger.debug(f"Field identification prompt:\n{scoring_prompt}")

        response = await client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[
                {"role": "user", "content": scoring_prompt}
            ],
            temperature=0.1, # Keep low for deterministic output (field ID or None)
            max_tokens=50, # Max length of a field ID + buffer
            # No specific response format needed, just expect string output
        )

        result_text = response.choices[0].message.content.strip()
        logger.debug(f"Raw field identification response from OpenAI: '{result_text}'")

        # Validate the response
        if result_text == "None":
            logger.info("OpenAI indicated no clear field match ('None').")
            return None
        elif result_text in pending_fields:
            # Check if the returned ID is actually one of the fields we asked about
            logger.info(f"OpenAI identified best match: '{result_text}'")
            return result_text
        elif result_text in ONBOARDING_FIELD_ORDER:
             # It identified a valid field, but one that wasn't pending right now
             logger.warning(f"OpenAI identified field '{result_text}', but it was not in the pending list {pending_fields}. Treating as no match.")
             return None
        else:
            logger.error(f"Received unexpected/invalid field ID from OpenAI: '{result_text}'. Expected one of {pending_fields} or 'None'.")
            return None

    except Exception as e:
        logger.error(f"Error during OpenAI field identification: {e}", exc_info=True)
        return None # Indicate failure

print("Field scoring function updated for single field identification.") 