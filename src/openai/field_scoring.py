import logging
import json
from typing import List, Dict, Optional, Tuple

from .client import get_openai_client
from .. import config
from ..core.context_builder import ContextBuilder
from ..core.onboarding_prompts import ONBOARDING_FIELD_ORDER # Import for validation

logger = logging.getLogger(__name__)

async def score_message_against_fields(
    context_builder: ContextBuilder,
    user_message: str,
    all_fields: List[str]
) -> Optional[str]: # Return type is now Optional[str] (the field ID or None)
    """Identifies which single onboarding field a user message best answers using OpenAI.

    Args:
        context_builder: An instance of ContextBuilder already built with context.
        user_message: The latest message from the user.
        all_fields: A list of all field IDs to check against (typically ONBOARDING_FIELD_ORDER).

    Returns:
        The ID of the best matching field, or None if no clear match is found
        or if scoring fails.
    """
    if not all_fields:
        logger.info("No fields to score against.")
        return None

    client = get_openai_client()
    if not client:
        logger.error("OpenAI client is not available for field scoring.")
        return None

    # Get filled and pending fields for hybrid approach awareness
    filled_fields, pending_fields = context_builder.get_onboarding_status()
    
    # Use the context builder to format the specific prompt for scoring against ALL fields
    scoring_prompt = context_builder.format_prompt_for_scoring(user_message, all_fields)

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

        # Validate the response - now accept any valid field, not just pending ones
        if result_text == "None":
            logger.info("OpenAI indicated no clear field match ('None').")
            return None
        elif result_text in all_fields:
            # Valid field identified, even if already filled
            is_pending = result_text in pending_fields
            is_filled = result_text in filled_fields
            
            if is_pending:
                logger.info(f"OpenAI identified pending field: '{result_text}'")
            elif is_filled:
                logger.info(f"OpenAI identified already filled field: '{result_text}' - will update/append")
            else:
                logger.warning(f"OpenAI identified valid field '{result_text}' with unusual status")
                
            # Return the field ID regardless of status - handlers will decide what to do
            return result_text
        else:
            logger.error(f"Received unexpected/invalid field ID from OpenAI: '{result_text}'. Expected one of {all_fields} or 'None'.")
            return None

    except Exception as e:
        logger.error(f"Error during OpenAI field identification: {e}", exc_info=True)
        return None # Indicate failure

print("Field scoring function updated for hybrid approach - scoring against all fields.") 