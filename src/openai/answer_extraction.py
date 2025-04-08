import logging
from typing import Optional

from .client import get_openai_client
from .. import config
from ..core.context_builder import ContextBuilder
from ..core.onboarding_prompts import ONBOARDING_FIELDS_MAP

logger = logging.getLogger(__name__)

async def extract_answer(
    context_builder: ContextBuilder,
    combined_message: str,
    matched_field_id: str
) -> Optional[str]:
    """Extracts the concise answer to a specific question from the user's message.

    Args:
        context_builder: ContextBuilder with loaded context.
        combined_message: The user's full (potentially multi-line) message.
        matched_field_id: The ID of the onboarding field that the message answered.

    Returns:
        The extracted concise answer string, or None if extraction fails.
    """
    client = get_openai_client()
    if not client:
        logger.error("OpenAI client not available for answer extraction.")
        return None

    question_info = ONBOARDING_FIELDS_MAP.get(matched_field_id)
    if not question_info:
        logger.error("Cannot extract answer for unknown field_id: {}".format(matched_field_id))
        return None
    question_prompt = question_info['prompt']
    
    conversation_history = context_builder.get_conversation_history_prompt()

    # Define special instruction for user_type field
    user_type_instruction = ""
    if matched_field_id == "user_type":
        user_type_instruction = "**SPECIAL INSTRUCTION FOR USER_TYPE FIELD:** If this is a user_type question, your answer MUST be EXACTLY \"potential client\" OR \"potential hire\" - do not return any other text or variations.\n\n"

    system_prompt = (
        "You are a highly accurate information extraction assistant. Your task is to carefully analyze the 'User\'s Latest Message' and the 'Conversation History' to extract the **complete and concise answer** to the specific 'Target Question' asked by the Assistant.\n\n"
        "Conversation History (for context):\n---\n{}\n---\n"
        "Target Question (Field ID: {}): '{}'\n---\n"
        "User's Latest Message:\n---\n{}\n---\n\n"
        "Analysis Instructions:\n"
        "1.  **Identify Intent:** First, determine the user\'s primary intent in their *latest message* regarding the 'Target Question':\n"
        "    *   **Refusal:** Are they clearly refusing to answer (e.g., \"skip\", \"none\", \"n/a\", \"pass\", \"I\'d rather not say\")? If yes, STOP and respond ONLY with `[USER_REFUSED]`."
        "    *   **Clarification Request:** Are they asking for clarification *about* the Target Question itself? If yes, STOP and respond ONLY with `None`.\n"
        "    *   **Providing Answer:** Does the message contain information intended to answer the Target Question? Proceed to Step 2.\n"
        "    *   **Unrelated:** Is the message completely unrelated conversation? Respond ONLY with `None`.\n"
        "2.  **Extract Answer:** If the intent is to provide an answer:\n"
        "    *   Carefully read the 'User\'s Latest Message'. The answer might be stated directly, OR it might be implied, OR the user might refer back to information given earlier in the 'Conversation History' (e.g., \"like I mentioned about my startup\").\n"
        "    *   Synthesize all relevant pieces of information *from the User\'s Latest Message and any direct references to history* into a single, coherent answer that fully addresses the 'Target Question'.\n"
        "    *   **Be complete but concise.** Remove conversational filler (\"well...\", \"I guess...\", \"so yeah\"), but include all essential details needed to answer the question thoroughly. For list-based questions (like resources/challenges), extract the distinct items.\n"
        "    *   If, after careful analysis, the message contains *no relevant information* to answer the Target Question, respond ONLY with `None`.\n\n"
        "{}"
        "Output Format: Respond ONLY with the single extracted answer string OR `[USER_REFUSED]` OR `None`. Do not add explanations."
    ).format(
        conversation_history,
        matched_field_id,
        question_prompt,
        combined_message,
        user_type_instruction
    )

    try:
        logger.info("Requesting OpenAI answer extraction/refusal detection for field '{}'.".format(matched_field_id))
        logger.debug("Answer extraction prompt:\n{}".format(system_prompt))

        response = await client.chat.completions.create(
            model=config.OPENAI_MODEL, # Use configured model (gpt-4o-mini)
            messages=[
                {"role": "system", "content": system_prompt}
                # User message is part of the system prompt context
            ],
            temperature=0.0, # Be precise in extraction
            max_tokens=150, # Max length of a reasonable extracted answer
            n=1,
            stop=None
        )

        extracted_result = response.choices[0].message.content.strip()
        
        if extracted_result == "[USER_REFUSED]":
            logger.info("User refused to answer field '{}'.".format(matched_field_id))
            return "[USER_REFUSED]"
        elif extracted_result.lower() == "none":
            logger.info("No answer or refusal detected for field '{}'.".format(matched_field_id))
            return None
        elif extracted_result:
            # Special post-processing for user_type field
            if matched_field_id == "user_type":
                extracted_lower = extracted_result.lower()
                if "client" in extracted_lower:
                    logger.info("Normalized user_type answer to 'potential client'")
                    return "potential client"
                elif "hire" in extracted_lower:
                    logger.info("Normalized user_type answer to 'potential hire'")
                    return "potential hire"
                else:
                    logger.warning("Invalid user_type answer: '{}', returning None".format(extracted_result))
                    return None
            
            logger.info("Extracted answer for '{}': '{}'...".format(matched_field_id, extracted_result[:100]))
            return extracted_result
        else:
            logger.warning("OpenAI returned empty response for answer extraction of field '{}'.".format(matched_field_id))
            return None

    except Exception as e:
        logger.error("Error during OpenAI answer extraction for field '{}': {}".format(matched_field_id, e), exc_info=True)
        return None # Indicate failure

print("Answer extraction function defined.") 