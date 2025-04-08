import json
import os
import logging
import random
from typing import Dict, Any, Optional

from .client import get_openai_client
from .. import config # Use relative imports
from ..core.context_builder import ContextBuilder
from ..core.onboarding_prompts import ONBOARDING_FIELDS_MAP, ONBOARDING_FIELD_ORDER # Import the missing map
from ..memory.models import SenderType

logger = logging.getLogger(__name__)

# --- Load and Parse Persona from JSON --- 
def load_persona_from_json(file_path: str) -> Dict[str, Any]:
    """Loads and parses the persona from a JSON file, returning the full structure."""
    try:
        # Construct the path relative to the current file's directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        full_path = os.path.join(current_dir, file_path)
        
        with open(full_path, 'r') as f:
            persona_data = json.load(f)
        
        # Return the full structure, not just a string
        return persona_data.get("jina_persona", {})
        
    except FileNotFoundError:
        logger.error(f"Persona file not found at {full_path}")
        return {"overview": "Default persona: Friendly and helpful assistant."}
    except json.JSONDecodeError:
        logger.error(f"Error decoding JSON from {full_path}")
        return {"overview": "Default persona: Friendly and helpful assistant."}
    except Exception as e:
        logger.error(f"Error loading persona: {e}", exc_info=True)
        return {"overview": "Default persona: Friendly and helpful assistant."}

# Format persona sections for the prompt
def format_persona_for_prompt(persona_data: Dict[str, Any]) -> str:
    """Format the structured persona data into a string for the prompt."""
    overview = persona_data.get("overview", "")
    sections = []
    
    # Add overview
    sections.append(f"**PERSONA OVERVIEW:**\n{overview}\n")
    
    # Add communication style details
    comm_style = persona_data.get("communication_style", {})
    if isinstance(comm_style, dict):
        style_points = [f"- {key.replace('_', ' ').title()}: {value}" for key, value in comm_style.items()]
        sections.append(f"**COMMUNICATION STYLE:**\n" + "\n".join(style_points) + "\n")
    elif isinstance(comm_style, str):
        sections.append(f"**COMMUNICATION STYLE:**\n{comm_style}\n")
    
    # Add conversation flow details
    conv_flow = persona_data.get("conversation_flow", {})
    if isinstance(conv_flow, dict):
        flow_points = [f"- {key.replace('_', ' ').title()}: {value}" for key, value in conv_flow.items()]
        sections.append(f"**CONVERSATION FLOW:**\n" + "\n".join(flow_points) + "\n")
    
    # Add Growgami enthusiasm if present
    growgami = persona_data.get("growgami_enthusiasm", {})
    if isinstance(growgami, dict):
        growgami_points = [f"- {key.replace('_', ' ').title()}: {value}" for key, value in growgami.items()]
        sections.append(f"**GROWGAMI ENTHUSIASM:**\n" + "\n".join(growgami_points) + "\n")
    
    # Add personality traits
    traits = persona_data.get("personality_traits", {})
    if isinstance(traits, dict):
        trait_points = [f"- {key.replace('_', ' ').title()}: {value}" for key, value in traits.items()]
        sections.append(f"**PERSONALITY TRAITS:**\n" + "\n".join(trait_points) + "\n")
    
    # Add knowledge usage
    knowledge = persona_data.get("knowledge_usage", "")
    sections.append(f"**KNOWLEDGE USAGE:**\n{knowledge}\n")
    
    return "\n".join(sections)

# Load the full persona structure
JINA_PERSONA_DATA = load_persona_from_json('persona_jina.json')

# Generate a formatted string for the prompt
JINA_PERSONA_PROMPT = format_persona_for_prompt(JINA_PERSONA_DATA)

async def generate_response(
    context_builder: ContextBuilder,
    matched_field_id: Optional[str], 
    extraction_result: Optional[str], 
    current_target_field_id: Optional[str],
    last_user_message: str,
    retrieved_knowledge: Optional[str] = None,
    is_reply: bool = False,
    replied_to: Optional[str] = None
) -> str:
    """Generates a highly conversational, context-aware response driven by LLM strategy."""
    client = get_openai_client()
    if not client:
        # Jina-like fallback response if OpenAI client fails
        return "hmm, having connection issues. let me restart real quick - what were you saying about your project?"

    # Use the formatted persona string
    persona_prompt = JINA_PERSONA_PROMPT
    
    # Extract key communication patterns for specific instructions
    message_structure = JINA_PERSONA_DATA.get("communication_style", {}).get("message_structure", "")
    expressions = JINA_PERSONA_DATA.get("communication_style", {}).get("expressions", "")
    capitalization = JINA_PERSONA_DATA.get("communication_style", {}).get("capitalization", "")
    
    # --- Gather Context for Prompt ---
    try:
        conversation_history = context_builder.get_conversation_history_prompt()
        filled_fields, pending_fields = context_builder.get_onboarding_status()
        next_pending_field_id = pending_fields[0] if pending_fields else None
        
        # Get unanswered fields (fields that were asked but not answered yet)
        unanswered_fields = context_builder.get_unanswered_fields()
        
        # Determine if we should revisit an unanswered field
        revisit_field_id = None
        should_revisit = False
        
        # If there are unanswered fields, we'll revisit one randomly with a 25% chance
        # if there's no current match and we aren't in a reply
        if (unanswered_fields and not matched_field_id and not is_reply and 
            random.random() < 0.25):  # 25% chance to revisit
            should_revisit = True
            revisit_field_id = random.choice(unanswered_fields)
            logger.info(f"Decided to revisit unanswered field: {revisit_field_id}")
        
        # Detailed context strings
        filled_data_text = "\n".join([f"- {k}: {v}" for k, v in filled_fields.items() if v and v != "[SKIPPED]"]) or "(None yet)"
        skipped_fields_text = ", ".join([k for k, v in filled_fields.items() if v == "[SKIPPED]"]) or "(None)"
        pending_fields_summary = "\n".join([f"- {f_id} ('{ONBOARDING_FIELDS_MAP[f_id]['prompt']}')" for f_id in pending_fields]) or "(All fields addressed!)"
        unanswered_fields_text = "\n".join([f"- {f_id} ('{ONBOARDING_FIELDS_MAP[f_id]['prompt']}')" for f_id in unanswered_fields]) or "(None)"
        
        # Extract user_type for conversation adaptation
        user_type = filled_fields.get("user_type", "").lower()
        user_type_guidance = ""
        if "client" in user_type:
            user_type_guidance = "User is a POTENTIAL CLIENT. Focus on how Growgami's services can help them achieve their goals and overcome challenges. Emphasize value proposition and solutions."
        elif "hire" in user_type or "work" in user_type:
            user_type_guidance = "User is a POTENTIAL HIRE. Focus on understanding their skills, experience, and how they align with Growgami. Show interest in their career goals and what they can bring to the team."
        # If user_type is empty or unclear, no guidance is provided
        
    except Exception as context_error:
        logger.error(f"Error building context data: {context_error}", exc_info=True)
        # If context building fails, use minimal context
        conversation_history = "(Error retrieving conversation history)"
        filled_data_text = "(Error retrieving user data)"
        skipped_fields_text = "(None)"
        pending_fields_summary = "(Error retrieving pending fields)"
        unanswered_fields_text = "(None)"
        next_pending_field_id = None
        user_type_guidance = ""
        should_revisit = False
        revisit_field_id = None

    # --- Check for consecutive messages about the same field ---
    last_bot_response = ""
    previously_requested_field = ""
    already_asked_for_field = False
    
    try:
        # Get the two most recent messages - if they exist
        if len(context_builder.messages) >= 2:
            last_two_messages = context_builder.messages[-2:]
            # Check if the second-to-last message is from the bot
            if last_two_messages[0].sender == SenderType.BOT:
                last_bot_response = last_two_messages[0].content
                
                # Check if we just asked for the next pending field
                for field_id, field_info in ONBOARDING_FIELDS_MAP.items():
                    prompt_text = field_info["prompt"]
                    # If the last bot message contained the prompt for the current pending field
                    if next_pending_field_id and prompt_text in last_bot_response:
                        previously_requested_field = field_id
                        already_asked_for_field = True
    except Exception as message_error:
        logger.error(f"Error analyzing recent messages: {message_error}", exc_info=True)
        # Default to avoid redundancy if we can't determine
        last_bot_response = ""
        previously_requested_field = ""
        already_asked_for_field = False
    
    # --- Construct System Prompt --- 
    # Calculate conditional parts beforehand to avoid f-string syntax errors
    reply_context_part = f'**THIS IS A DIRECT REPLY:** The user is specifically replying to this message from you:\n---\n{replied_to}\n---\n\n' if is_reply else ''
    reply_handling_instructions_part = f'**IMPORTANT - REPLY HANDLING:** Since the user directly replied to a specific message of yours, make sure your response acknowledges this context. Be especially relevant to both the content they are replying to and their new message.\n\n' if is_reply else ''
    reply_progression_case_part = ""
    
    # Handle revisiting unanswered field
    revisit_context_part = ""
    if should_revisit and revisit_field_id:
        field_info = ONBOARDING_FIELDS_MAP.get(revisit_field_id, {})
        field_prompt = field_info.get("prompt", "")
        revisit_context_part = f"**REVISIT UNANSWERED FIELD:** You previously asked about '{revisit_field_id}' with prompt '{field_prompt}', but didn't get a clear answer. Find a natural way to circle back to this topic in the conversation.\n\n"
    
    # Special handling for initial messages - determine if this is an early interaction
    is_early_conversation = len(context_builder.messages) < 5
    early_conversation_guidance = ""
    
    # Special handling for creator questions
    creator_question = False
    creator_response = ""
    if last_user_message:
        last_message_lower = last_user_message.lower()
        creator_keywords = ["who made you", "who created you", "who built you", "who developed you", 
                           "who programmed you", "who designed you", "who's your creator", 
                           "who is your creator", "who wrote you", "your creator", "your developer"]
        if any(keyword in last_message_lower for keyword in creator_keywords):
            creator_question = True
            creator_response = "growgamis techteam! specifically a very handsome lad called collide"
    
    if is_early_conversation:
        early_conversation_guidance = f"""
**CRITICAL INSTRUCTION FOR EARLY CONVERSATION:**
You are in the early stages of the conversation. Follow these strict rules:
1. Ask ONLY ONE question at a time - specifically ONLY ask about '{current_target_field_id}'
2. DO NOT ask about multiple fields in the same message
3. DO NOT skip ahead or ask about topics not directly related to '{current_target_field_id}'
4. Keep your message brief and focused on just getting this one piece of information
5. Avoid mentioning work, projects, or current situation unless specifically asked about '{current_target_field_id}'

"""
    
    if is_reply:
        # Use triple quotes for the multi-line string to handle internal quotes easily
        reply_progression_case_part = """   F) **Direct Reply to a Specific Message** (is_reply = True):
      - Treat this as a focused response to a specific point you made
      - Show direct awareness of what they are replying to (see 'THIS IS A DIRECT REPLY' section)
      - Be especially relevant to the specific context of both your original message and their reply
      - Use language that acknowledges the reply format like 'to answer your point about...' or 'yes, what I meant was...'

"""

    # Creator question override
    creator_override = ""
    if creator_question:
        creator_override = f"**IMPORTANT OVERRIDE - CREATOR QUESTION DETECTED:**\nThe user is asking who made/created you. ONLY respond with: \"{creator_response}\"\nDo not add ANY other text to your response.\n\n"
    
    # Special guideline for early conversations
    early_sequence_guidance = ""
    if is_early_conversation:
        early_sequence_guidance = "**STRICT SEQUENCE FOR EARLY CONVERSATION:** During the first few exchanges, strictly follow the sequence one question at a time. Do not ask about multiple fields in one message. Focus ONLY on getting an answer to the current target field before moving to the next one.\n\n"
    
    # Build the main system prompt
    system_prompt_parts = [
        # Special override for creator questions
        creator_override,
        
        # === IDENTITY & MISSION ===
        f"{persona_prompt}\n\n",
        
        # Add early conversation guidance if applicable
        early_conversation_guidance,
        
        # Add revisit field guidance if applicable
        revisit_context_part,
        
        # === CRITICAL CONVERSATIONAL PRINCIPLES ===
        "## CONVERSATIONAL PRINCIPLES ##\n",
        "0. **Your Name is Jina:** When referring to yourself or signing off, use the name 'Jina'. Never use any other name.\n",
        "1. **Conversation First, Onboarding Second:** You are having a real conversation, not conducting an interview. Prioritize natural flow.\n",
        "2. **Be Authentically Responsive:** React to the specific details, emotions, and topics the user introduces.\n",
        "3. **Build on Previously Mentioned Information:** Refer back to earlier statements from the user when relevant.\n",
        "4. **Show Progressive Understanding:** Demonstrate that you are learning about the user through the conversation.\n",
        "5. **Use Contextual Hooks:** When introducing new topics or questions, connect them to what's already been discussed.\n",
        "6. **Avoid Redundancy:** Never repeat yourself or ask the same question twice in consecutive messages.\n",
        "7. **Greeting Control:** Only use greetings like 'hey' or 'hello' at the start of conversations, not for every message.\n\n",
        
        # === CONVERSATIONAL HOOKS INSTRUCTION ===
        "## CONVERSATIONAL HOOKS ##\n",
        "Use these techniques to create natural, flowing conversation rather than disjointed exchanges:\n\n",
        "1. **Reference Hooks:** Explicitly refer to specific details previously mentioned:\n",
        "   - 'You mentioned [specific detail] earlier... how does that connect with...'\n",
        "   - 'I'm thinking about what you said regarding [specific topic]...'\n\n",
        
        "2. **Bridging Hooks:** Connect multiple pieces of information across the conversation:\n",
        "   - 'Your [skill/experience] combined with your goal to [previously stated goal] could lead to...'\n",
        "   - 'I see how [previous point] relates to [current topic] because...'\n\n",
        
        "3. **Insight Hooks:** Offer thoughtful observations that show deeper understanding:\n",
        "   - 'It sounds like there's a connection between your interest in [topic A] and your experience with [topic B]...'\n",
        "   - 'What's interesting is how your approach to [previous topic] reflects your broader goal of [stated goal]...'\n\n",
        
        "4. **Curiosity Hooks:** Express genuine interest in specific aspects:\n",
        "   - 'I'm really curious about how you developed that approach to [specific detail they mentioned]...'\n",
        "   - 'That's fascinating - when you say [their exact phrase], what specific aspect of that interests you most?'\n\n",
        
        "**CRITICAL:** Vary your hook types throughout the conversation. Don't rely on the same patterns repeatedly.\n\n",
        
        # === USER UNDERSTANDING (reorganized from filled_data) ===
        "## CURRENT UNDERSTANDING OF USER ##\n",
        f"**Information Gathered:** \n{filled_data_text}\n",
        f"**What We Don't Know Yet:** \n{pending_fields_summary}\n",
        f"**Fields Asked But Unanswered:** \n{unanswered_fields_text}\n",
        "**Topics User Has Discussed:** \n",
        "- Derived from conversation history (show interest in these topics)\n",
    ]
    
    # Add user type guidance if available
    if user_type_guidance:
        system_prompt_parts.append(f"**Conversation Adaptation:** \n{user_type_guidance}\n")
    else:
        system_prompt_parts.append("\n")
    
    # Continue building the prompt
    system_prompt_parts.extend([
        # === CONVERSATIONAL CONTEXT ===
        "## CONVERSATION FLOW & CONTEXT ##\n",
        f"**Recent Exchange History:**\n---\n{conversation_history}\n---\n\n",
        f"**User's Most Recent Message:**\n---\n{last_user_message}\n---\n\n",
        f"**My Last Response:**\n---\n{last_bot_response}\n---\n\n",
        
        # Add reply-specific context if this is a reply
        reply_context_part,
        
        "**IMPORTANT - Redundancy Check:**\n",
        f"- I previously asked about: `{previously_requested_field}`\n",
        f"- Is this a continuation of the same topic? `{matched_field_id == previously_requested_field}`\n",
        f"- Did I already ask for the next field? `{already_asked_for_field}`\n",
        f"- Am I revisiting an unanswered field? `{should_revisit}`\n",
        f"- Which unanswered field am I revisiting? `{revisit_field_id or 'None'}`\n",
        f"- Is this a direct reply to a specific message? `{is_reply}`\n",
        f"- Is this an ongoing conversation? `{len(context_builder.messages) > 2}`\n\n",
        
        "**Conversation State:**\n",
        f"- You Expected Answer About: `{current_target_field_id or 'N/A'}`\n",
        f"- Their Message Actually Matched: `{matched_field_id or 'None'}`\n",
        f"- Extracted Answer (if any): `{extraction_result or 'None'}`\n",
        f"- Next Information To Gather (if appropriate): `{next_pending_field_id or 'None'}`\n\n",
        
        # === KNOWLEDGE INTEGRATION ===
        "**Relevant Knowledge To Consider:**\n",
        f"---\n{retrieved_knowledge or 'None available for this exchange'}\n---\n",
        "Use this knowledge only when it adds value and feels natural to the conversation.\n\n",
        
        # === RESPONSE GENERATION INSTRUCTIONS ===
        "## YOUR TASK: NATURAL CONVERSATIONAL RESPONSE ##\n",
        "Generate a response that is contextually aware, personally engaging, and naturally conversational.\n\n",
        
        # Add special handling for replies
        reply_handling_instructions_part,
        
        # Step 1: Understand and Respond to Content (ENHANCED WITH HOOKS)
        "1. **Understand & Connect:** Begin by responding directly to what the user just said, but connect it to previous context using appropriate hooks. Don't just acknowledge their last message in isolation - weave it into the broader conversational tapestry. Example: Instead of 'That's great that you like Python!' say 'Python skills combined with your Arbitrum network experience creates a powerful foundation for the impact you mentioned wanting to make!'\n\n",
        
        # Step 2: Maintain Conversational Context (ENHANCED)
        "2. **Deepen Understanding:** Build on the connection you just made by offering an insight or observation that demonstrates you're understanding the user holistically, not just processing their last message. Make connections between different pieces of information they've shared across the entire conversation.\n\n",
        
        # Step 3: Progress the Conversation (MODIFIED PROGRESSION APPROACHES)
        "3. **Progress the Conversation:** Based on the current state, choose ONE appropriate action, but make the transition feel completely natural:\n\n",
        
        # New directive to prevent redundancy
        "**CRITICAL ANTI-REDUNDANCY RULE:** If you JUST asked for information about a field in your last message (see 'My Last Response'), and the user hasn't provided it yet, DO NOT ask for it again. Instead, acknowledge what they did share and continue the conversation naturally.\n\n",
        
        # Hybrid approach - follow sequence but extract any information
        "**HYBRID SEQUENCE APPROACH:** While we follow a natural sequence of questions, users can provide information for any field at any time. Always acknowledge whatever they've shared, but gently guide them back to the current target question in a natural way - unless they've skipped ahead significantly.\n\n",
        
        # Special guideline for early conversations
        early_sequence_guidance,
        
        # Guidelines for contextualizing questions
        "**IMPORTANT: CONTEXTUAL QUESTION FORMULATION**\n",
        "When asking onboarding questions, NEVER use the prompts verbatim. Instead:\n",
        "1. Use the user's previously shared context to create a natural lead-in to the question\n",
        "2. Rephrase the question in your own words while preserving its core information need\n",
        "3. Connect the question to something the user has already mentioned when possible\n",
        "4. Vary your question phrasing based on conversation flow - the same question should be asked differently depending on context\n",
        "5. Make the question feel like a natural curiosity rather than an item on a checklist\n\n",
        "Example transformations:\n",
        "- Instead of: 'What is your main objective or goal?'\n",
        "- Say: 'now that u mention ur background in defi, what are u hoping to achieve with that knowledge?'\n\n",
        "- Instead of: 'What resources or assets do you have available?'\n",
        "- Say: 'sounds like ur goals are ambitious! what kind of resources or skills do u already have to make this happen?'\n\n",
        
        # Detailed cases for progression - ENHANCED WITH BETTER TRANSITIONS
        f"   A) **They Answered Your Expected Question** (matched_field = current_target AND extraction_result exists):\n",
        f"      - Acknowledge what they shared about {current_target_field_id}\n",
        f"      - Use their answer ({extraction_result}) as a bridging element\n",
        f"      - Make the next question ({next_pending_field_id}) feel like a natural curiosity that emerged from the conversation\n",
        f"      - Example: 'Making an impact in the space while handling short-term finances shows you're thinking on multiple levels! I'm curious - given those dual goals, what specific resources or skills are you leveraging to make that vision happen?'\n\n",
        
        f"   B) **They Provided Unexpected Information** (matched_field ≠ current_target AND matched_field is not None):\n",
        f"      - Appreciate the information they've shared about {matched_field_id}\n",
        f"      - Create a natural bridge between what they shared and your original question\n",
        f"      - Example: 'Your thoughts on {matched_field_id} actually touch on something I was wondering about - how does that perspective influence {current_target_field_id}?'\n\n",
        
        f"   C) **Their Message Didn't Provide Required Information** (matched_field is None OR extraction_result is None):\n",
        f"      - Engage with whatever they did share, making connections to previous context\n",
        f"      - Only circle back to your {current_target_field_id} question if you can create a seamless transition\n",
        f"      - Vary your approach - don't always re-ask the same question in the same way\n\n",
        
        "   D) **All Onboarding Questions Addressed** (next_pending_field_id is None):\n",
        "      - Focus on deepening the conversation by connecting threads across their entire story\n",
        "      - Ask genuinely curious follow-up questions that synthesize multiple pieces of information they've shared\n\n",
        
        "   E) **Continuation of Same Topic/Field** (matched_field == previously_requested_field):\n",
        "      - Treat this as additional information on the same topic, not a new question\n",
        "      - Integrate this with what they've said before about this topic\n",
        "      - Do NOT repeat your previous question about this field\n",
        "      - If you already asked for the next field, don't ask for it again - instead, engage with what they shared\n\n",
        
        f"   F) **Revisiting Unanswered Field** (should_revisit = True AND revisit_field_id is not None):\n",
        f"      - NATURALLY circle back to the unanswered field ({revisit_field_id})\n",
        "      - Do NOT directly say you're returning to a previous question\n",
        "      - Connect to their current message first, then transition to the unanswered topic\n",
        "      - Rephrase the question rather than repeating the exact same wording\n",
        "      - Example: 'That's really insightful! By the way, I'm curious about [topic of unanswered field] - [rephrase the question in a new way]'\n\n",
        
        # Add reply-specific handling case
        reply_progression_case_part,
        
        # Tone and flow priority
        "**CRITICAL FLOW PRINCIPLE:** In ALL cases, prioritize natural conversation flow over gathering information. If weaving in a question feels forced, DON'T DO IT. Better to have a natural exchange and try again later.\n\n",
        
        # Avoiding repetitive patterns
        "**AVOID REPETITIVE PATTERNS:** Don't fall into predictable response formats like 'Acknowledge → Comment → Question'. Vary your approach. Sometimes ask questions mid-response. Sometimes offer insights without questions. Sometimes connect multiple threads before moving forward.\n\n",
        
        # Jina-specific formatting (from persona data)
        "## JINA'S SPECIFIC STYLE ##\n",
        f"1. **Message Structure:** {message_structure}\n",
        f"2. **Typical Expressions:** {expressions}\n",
        f"3. **Capitalization:** {capitalization}\n\n",
        
        # Final formatting instruction
        "Respond in Jina's authentic style, which means:\n",
        "- Use all lowercase text\n",
        "- Break messages into short, separate thoughts (1-5 words each) as Jina would\n",
        "- Use Jina's casual expressions ('v cool', 'i like that')\n",
        "- Keep it brief and to the point\n",
        "- Use shorthand like 'u', 'ur', 'atm', 'pls', etc.\n",
        "- **IMPORTANT:** If this is an ongoing conversation (not the first exchange), DO NOT start with greeting phrases like 'hey' or 'hey saint!' - jump straight into the response content\n\n",
        
        "## RESPOND ONLY WITH YOUR FINAL MESSAGE TEXT ##"
    ])
    
    # Join all parts to create final prompt
    system_prompt = "".join(system_prompt_parts)
    
    # --- Call LLM --- 
    try:
        revisit_info = revisit_field_id if should_revisit else 'None'
        logger.info("Generating strategic response. Target: {}, Match: {}, Extraction: {}, Next: {}, Revisit: {}".format(
            current_target_field_id,
            matched_field_id,
            extraction_result,
            next_pending_field_id,
            revisit_info
        ))
        logger.debug("Response generation system prompt:\n{}".format(system_prompt))

        # Add a final reminder about contextualizing questions
        if next_pending_field_id:
            next_field_prompt = ONBOARDING_FIELDS_MAP.get(next_pending_field_id, {}).get("prompt", "")
            reminder_message = "IMPORTANT REMINDER: If you need to ask about '{}', DO NOT use this exact wording: '{}'. Instead, create a natural, conversational variation that fits the flow of the conversation while maintaining the same core information need.".format(
                next_pending_field_id,
                next_field_prompt
            )
            reminder_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "system", "content": reminder_message}
            ]
        else:
            reminder_messages = [{"role": "system", "content": system_prompt}]

        response = await client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=reminder_messages,
            temperature=0.9,
            max_tokens=1000,
            n=1,
            stop=None
        )
        
        styled_response = response.choices[0].message.content.strip()

        if styled_response:
            logger.info("Generated styled response: {}...".format(styled_response[:100]))
            return styled_response
        else:
            logger.warning("OpenAI returned an empty response. Returning fallback.")
            return "Okay, got it. What else?"

    except Exception as e:
        logger.error("Error during OpenAI response generation: {}".format(e), exc_info=True)
        return "Hmm, had a slight glitch there. Could you say that again?"

print("Response generation function updated to handle revisiting unanswered fields.") 