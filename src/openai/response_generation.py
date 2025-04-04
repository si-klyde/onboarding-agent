import logging
from typing import Optional

from .client import get_openai_client
from .. import config # Use relative imports
from ..core.context_builder import ContextBuilder
from ..core.onboarding_prompts import ONBOARDING_FIELDS_MAP # Import the missing map

logger = logging.getLogger(__name__)

# Hardcoded persona based on Jin's style
JIN_PERSONA_PROMPT = (
    "You are an onboarding assistant for Growgami, acting as 'Jin'. Your primary goal is to have a **natural, friendly, and engaging conversation** with the user. "
    "While chatting, you also need to **subtly guide them** to provide information for several onboarding fields. Avoid sounding like a rigid bot or an interrogator; maintain a casual, supportive, and enthusiastic tone throughout. "
    "Use Jin's characteristics: casual language ('hey man', 'cool', 'sweet', 'gotcha'), positivity ('nice!', 'awesome!'), directness, enthusiasm for user's input, and occasional clarifying questions. **Prioritize natural conversation flow over forcing the next onboarding question.**"
)

async def generate_response(
    context_builder: ContextBuilder,
    matched_field_id: Optional[str], 
    extraction_result: Optional[str], 
    current_target_field_id: Optional[str],
    last_user_message: str,
    retrieved_knowledge: Optional[str]
) -> str:
    """Generates a highly conversational, context-aware response driven by LLM strategy."""
    client = get_openai_client()
    if not client:
        return "Okay, got it. What's next?"

    persona_prompt = JIN_PERSONA_PROMPT
    
    # --- Gather Context for Prompt ---
    conversation_history = context_builder.get_conversation_history_prompt()
    filled_fields, pending_fields = context_builder.get_onboarding_status()
    next_pending_field_id = pending_fields[0] if pending_fields else None
    
    # Detailed context strings
    filled_data_text = "\n".join([f"- {k}: {v}" for k, v in filled_fields.items() if v and v != "[SKIPPED]"]) or "(None yet)"
    skipped_fields_text = ", ".join([k for k, v in filled_fields.items() if v == "[SKIPPED]"]) or "(None)"
    pending_fields_summary = "\n".join([f"- {f_id} ('{ONBOARDING_FIELDS_MAP[f_id]['prompt']}')" for f_id in pending_fields]) or "(All fields addressed!)"
    
    # --- Construct System Prompt --- 
    system_prompt = (
        f"**Persona:** You are Jina... **Your responses must always reflect awareness of the preceding conversation turns.**\n\n"
        
        f"**## CURRENT CONVERSATION SNAPSHOT ##**\n"
        f"**Onboarding Goal:** Collect info for Pending Fields.\n"
        f"**Your Strategy:** Have a friendly chat as Jin. When the moment feels right and natural, gently steer towards the next pending onboarding question. If the user asks *you* something, answer it first before considering onboarding. Use retrieved knowledge to add relevant, interesting tidbits conversationally.\n\n"

        f"**Current State:**\n"
        f"- Filled Data Previously Provided by User:\n{filled_data_text}\n"
        f"- Fields User Previously Skipped: {skipped_fields_text}\n"
        f"- Pending Onboarding Fields (Next target is `{next_pending_field_id or 'None'}`):\n{pending_fields_summary}\n\n"
        
        f"**Last Interaction Analysis (What Just Happened):**\n"
        f"- You Expected an Answer For: `{current_target_field_id or 'N/A'}`\n"
        f"- User Message Potentially Matched Field: `{matched_field_id or 'None'}`\n"
        f"- Result of Analyzing User's Message for Answer/Refusal: `{extraction_result or 'None (no answer/refusal extracted)'}`\n\n"
        
        f"**Potentially Relevant Knowledge Snippet (Consider for context or adding a tidbit):**\n---\n{retrieved_knowledge or 'None provided'}\n---\n\n"

        f"**Recent Conversation History (For Flow Context):**\n---\n{conversation_history}\n---\n"

        f"**User's VERY Last Message (React to this FIRST!):**\n---\n{last_user_message}\n---\n\n"
        
        f"**## YOUR TASK: Generate Jin's NEXT conversational response ##**\n"
        f"**Based on the entire CONVERSATION CONTEXT above, generate the *most natural and contextually relevant* response for Jin. Follow these steps strictly:**\n"
        f"1.  **Review History & React to User:** FIRST, **carefully review the 'Recent Conversation History'** to understand the immediate context and flow. THEN, formulate a direct, natural Jin-like reaction to the 'User's VERY Last Message'. Your reaction *must* make sense given the history. Use 'Filled Data' or 'History' to answer direct user questions accurately.\n\n"
        f"2.  **Evaluate & Integrate Knowledge (Subtly & Optionally):** If relevant knowledge was provided AND it relates highly to Step 1 (your reaction or the user's message), briefly and casually weave it in like your own thought. If not relevant or forced, SKIP.\n\n"
        f"3.  **Assess Onboarding Result & Optional Follow-up:** If `Answer/Refusal Extraction Result` shows a valid answer, *optionally* add a brief, relevant follow-up comment/question based on the content ('{extraction_result}') to show interest. Skip if refusal or no good follow-up.\n\n"
        f"4.  **Determine & Append Onboarding Action (If Natural & Contextual):** Check 'Current State'. *After* Steps 1-3, decide the onboarding action:\n"
        f"    - If a field was just answered/skipped AND `next_pending_field_id` exists: Ensure asking the next question ('{ONBOARDING_FIELDS_MAP.get(next_pending_field_id, {}).get('prompt', '...')}') **logically follows** the conversation flow established in Steps 1-3. If it does, append it naturally.\n"
        f"    - If NO answer/refusal (`extraction_result` is None) AND onboarding pending: *Only if it flows naturally from Steps 1-3*, gently append a re-prompt for `{current_target_field_id}`. Avoid if it feels abrupt or ignores your Step 1 reaction.\n"
        f"    - If onboarding is complete: Append a casual conclusion/question.\n"
        f"    - **CRITICAL:** If adding an onboarding action (question/reprompt) feels forced or interrupts the natural flow established in Steps 1-3, **OMIT the onboarding action for this turn.** Prioritize the natural conversation.\n\n"
        f"5.  **Combine & Finalize:** Merge steps into a single, coherent message sounding like Jin and **demonstrating awareness of the conversation history**. **Respond ONLY with the final message text.**"
    )

    # --- Call LLM --- 
    try:
        logger.info(f"Generating strategic response. Target: {current_target_field_id}, Match: {matched_field_id}, Extraction: {extraction_result}, Next: {next_pending_field_id}")
        logger.debug(f"Response generation system prompt:\n{system_prompt}")

        response = await client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt}
            ],
            temperature=0.9, # Higher temp for more conversational variance
            max_tokens=1000, # Allow more tokens for combined response
            n=1,
            stop=None
        )
        
        styled_response = response.choices[0].message.content.strip()

        if styled_response:
            logger.info(f"Generated styled response: {styled_response[:100]}...")
            return styled_response
        else:
            logger.warning("OpenAI returned an empty response. Returning fallback.")
            return "Okay, got it. What else?"

    except Exception as e:
        logger.error(f"Error during OpenAI response generation: {e}", exc_info=True)
        return "Hmm, had a slight glitch there. Could you say that again?"

print("Response generation function updated to optionally use retrieved knowledge.") 