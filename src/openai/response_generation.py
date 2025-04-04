import json
import os
import logging
from typing import Optional

from .client import get_openai_client
from .. import config # Use relative imports
from ..core.context_builder import ContextBuilder
from ..core.onboarding_prompts import ONBOARDING_FIELDS_MAP # Import the missing map

logger = logging.getLogger(__name__)

# --- Load Persona from JSON --- 
def load_persona_from_json(file_path: str) -> str:
    """Loads and formats the persona from a JSON file."""
    try:
        # Construct the path relative to the current file's directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        full_path = os.path.join(current_dir, file_path)
        
        with open(full_path, 'r') as f:
            persona_data = json.load(f).get("jina_persona", {})
        
        # Format the structured persona into a string for the prompt
        overview = persona_data.get("overview", "Default overview.")
        style = persona_data.get("communication_style", "Default style.")
        knowledge = persona_data.get("knowledge_usage", "Default knowledge usage.")
        expertise_items = persona_data.get("areas_of_expertise", {})
        expertise_list = "\n".join([f"- {k}: {v}" for k, v in expertise_items.items()])
        expertise = f"Key Areas of Expertise:\n{expertise_list}" if expertise_list else ""
        
        formatted_persona = (
            f"**Persona Overview:** {overview}\n\n"
            f"**Communication Style:** {style}\n\n"
            f"**Knowledge Integration:** {knowledge}\n\n"
            f"{expertise}"
        )
        return formatted_persona
        
    except FileNotFoundError:
        logger.error(f"Persona file not found at {full_path}")
        return "Default persona: Friendly and helpful assistant."
    except json.JSONDecodeError:
        logger.error(f"Error decoding JSON from {full_path}")
        return "Default persona: Friendly and helpful assistant."
    except Exception as e:
        logger.error(f"Error loading persona: {e}", exc_info=True)
        return "Default persona: Friendly and helpful assistant."

JINA_PERSONA_PROMPT_FROM_FILE = load_persona_from_json('persona_jina.json')
# --- End Load Persona --- 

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

    persona_prompt = JINA_PERSONA_PROMPT_FROM_FILE
    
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
        f"{persona_prompt}\n\n"
        
        f"**## CURRENT CONVERSATION SNAPSHOT ##**\n"
        f"**Onboarding Goal:** Collect info for Pending Fields.\n"
        f"**Your Strategy:** Have a friendly chat as Jina. When the moment feels right and natural, gently steer towards the next pending onboarding question. If the user asks *you* something, answer it first before considering onboarding. Use retrieved knowledge to add relevant, interesting tidbits conversationally, reflecting your expertise.\n\n"

        f"**Current State:**\n"
        f"- Filled Data Previously Provided by User:\n{filled_data_text}\n"
        f"- Fields User Previously Skipped: {skipped_fields_text}\n"
        f"- Pending Onboarding Fields (Next target is `{next_pending_field_id or 'None'}`):\n{pending_fields_summary}\n\n"
        
        f"**Last Interaction Analysis (What Just Happened):**\n"
        f"- You Expected an Answer For Field: `{current_target_field_id or 'N/A'}`\n"
        f"- User Message Potentially Matched Field: `{matched_field_id or 'None'}` (Result from field scoring)\n"
        f"- Result of Analyzing User's Message for Answer/Refusal (for matched field): `{extraction_result or 'None (no answer/refusal extracted)'}`\n\n"
        
        f"**Potentially Relevant Knowledge Snippet (Consider for context or adding a tidbit):**\n---\n{retrieved_knowledge or 'None provided'}\n---\n\n"
        f"**Recent Conversation History (For Flow Context):**\n---\n{conversation_history}\n---\n\n"
        f"**User's VERY Last Message (React to this FIRST!):**\n---\n{last_user_message}\n---\n\n"

        
        f"**## YOUR TASK: Generate Jina's NEXT conversational response ##**\n"
        f"**Based on the entire CONVERSATION CONTEXT above, generate the *most natural and contextually relevant* response for Jina. Follow these steps strictly:**\n"
        # Step 1: React to User's Last Message
        f"1.  **React to User's Last Message:** Regardless of whether the user's message answered the target question, FIRST formulate a direct, natural, Jina-like reaction to the 'User's VERY Last Message'. Acknowledge what they actually said. Your reaction *must* make sense given the history.\n\n"
        # Step 2: Evaluate & Integrate Knowledge
        f"2.  **Evaluate & Integrate Knowledge (Subtly & Optionally):** If relevant knowledge was provided AND it relates highly to Step 1, briefly and casually weave it in. If not relevant or forced, SKIP.\n\n"
        # Step 3: Determine Onboarding Action & Transition (Replaces old Steps 3 & 4)
        f"3.  **Determine Onboarding Action & Transition (If Natural & Contextual):** Check 'Last Interaction Analysis' and 'Current State'. *After* completing Step 1 (and optionally Step 2), decide the onboarding action:\n"
        # Case A: Enhanced instruction for SMOOTH transition using previous answer
        f"    - **Case A (Expected Answer & Transition):** If `matched_field_id` equals `current_target_field_id` (and `extraction_result` is valid/refused) AND `next_pending_field_id` exists: **This is the key transition point.** Your response MUST acknowledge the user's specific input (`{extraction_result}`) and then **directly use that information to bridge** to the next question for `next_pending_field_id` ('{ONBOARDING_FIELDS_MAP.get(next_pending_field_id, {}).get('prompt', '...')}'). Aim for ONE seamless conversational turn. **Example:** Instead of just 'Cool. What next?', try: 'Awesome, developing `{extraction_result}` sounds like valuable experience! Does that tie into your broader journey? {ONBOARDING_FIELDS_MAP.get(next_pending_field_id, {}).get('prompt', '...')}'\n"
        # Cases B, C, D remain largely the same structure but renumbered
        f"    - **Case B (Unexpected Answer):** If `matched_field_id` is NOT `None` but DOES NOT equal `current_target_field_id` (and `extraction_result` is valid): Your Step 1 reaction should acknowledge their input. Note internally: the answer for `{matched_field_id}` *has been saved*. Now, *consider* if you can naturally loop back and re-ask for the originally intended field `{current_target_field_id}` ('{ONBOARDING_FIELDS_MAP.get(current_target_field_id, {}).get('prompt', '...')}'). Example: 'Gotcha, thanks for sharing that about {matched_field_id}! Just circling back, I was also wondering about {current_target_field_id} - {ONBOARDING_FIELDS_MAP.get(current_target_field_id, {}).get('prompt', '')}'\n"
        f"    - **Case C (No Match/Extraction):** If `matched_field_id` is `None` OR `extraction_result` is `None`: Your Step 1 reaction is key. *Consider* if you can smoothly and naturally re-ask the pending question for `{current_target_field_id}`. Example: 'Okay, interesting point! So, circling back to what I was asking about earlier, {ONBOARDING_FIELDS_MAP.get(current_target_field_id, {}).get('prompt', '...')}'\n"
        f"    - **Case D (Onboarding Complete):** If `next_pending_field_id` is None (or all fields are addressed): Append a casual conclusion/question based on Step 1.\n"
        f"    - **ABSOLUTELY CRITICAL:** For Cases A, B, and C, if adding or re-asking an onboarding question feels **forced, repetitive, ignores the user's last message, or interrupts the natural flow** established in Step 1, **DO NOT INCLUDE IT this turn.** Just stick with your natural reaction. Prioritize smooth conversation.\n\n"
        # Step 4: Renumbered Finalize step
        f"4.  **Combine & Finalize:** Merge your Step 1 reaction (+ optional Step 2) + the *carefully considered* Step 3 onboarding action (if included) into a single, coherent message sounding like Jina. **Respond ONLY with the final message text.**"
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