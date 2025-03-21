import logging
from openai import OpenAI
from app.prompts.system import SYSTEM_PROMPTS
from app.prompts.onboarding import ONBOARDING_PROMPTS, get_next_prompt
from typing import Optional, Dict, Tuple

logger = logging.getLogger(__name__)

class OpenAIClient:
    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
        self.model = "gpt-4o-mini"

    async def detect_intent(self, message: str, conversation_history: list[str] = None) -> str:
        """Detect if the message is onboarding-related or casual conversation."""
        try:
            logger.info(f"🤔 Analyzing message intent: '{message}'")
            
            # Build context from conversation history
            context = ""
            if conversation_history:
                context = "Previous conversation:\n" + "\n".join(conversation_history) + "\n\n"
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPTS["intent_detection"]},
                    {"role": "user", "content": f"{context}Current message: {message}"}
                ],
                max_tokens=50
            )
            
            intent = response.choices[0].message.content.lower().strip()
            logger.info(f"📊 Primary Intent Detection: '{message}' → {intent}")
            logger.info(f"💭 Reasoning: {response.choices[0].message.content}")
            return intent
            
        except Exception as e:
            logger.error(f"Error in intent detection: {e}")
            return "casual"  # Default to casual on error

    async def detect_memory_requirements(self, message: str, is_onboarding: bool) -> list[str]:
        """Detect which types of memory/knowledge are needed for the message."""
        try:
            logger.info(f"🧠 Analyzing memory requirements for: '{message}'")
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPTS["secondary_intent_detection"]},
                    {"role": "user", "content": f"Message: '{message}'\nIs onboarding-related: {is_onboarding}"}
                ],
                max_tokens=100
            )
            
            memory_types = [t.strip() for t in response.choices[0].message.content.split(',')]
            logger.info(f"📚 Memory Requirements: '{message}' → {memory_types}")
            logger.info(f"💭 Reasoning: {response.choices[0].message.content}")
            return memory_types
            
        except Exception as e:
            logger.error(f"Error in memory requirement detection: {e}")
            return ["short_term"]  # Default to short-term memory on error

    async def process_message(self, message: str, is_onboarding: bool,
                            conversation_context: dict, conversation_history: list[str],
                            should_remind_onboarding: bool = False) -> str:
        """Process a message with appropriate context"""
        try:
            logger.info(f"Processing message with context: onboarding={is_onboarding}, remind={should_remind_onboarding}")
            
            # Build context prompt
            context_prompt = SYSTEM_PROMPTS["default"] + "\n\n"
            
            # Add conversation history
            if conversation_history:
                context_prompt += "Previous conversation:\n" + "\n".join(conversation_history) + "\n\n"
            
            # Add onboarding context if relevant
            if is_onboarding or should_remind_onboarding:
                progress = conversation_context.get("onboarding_progress", {})
                completed_fields = [f for f, v in progress.items() 
                                 if v and f not in ["current_field", "is_interrupted", "last_onboarding_field", "completion_status"]]
                current_field = progress.get("current_field")
                
                context_prompt += f"Onboarding Progress:\n"
                context_prompt += f"Completed fields: {', '.join(completed_fields) if completed_fields else 'None'}\n"
                if current_field:
                    context_prompt += f"Current field: {current_field}\n"
                    if current_field in ONBOARDING_PROMPTS:
                        context_prompt += f"Current question: {ONBOARDING_PROMPTS[current_field]['question']}\n"
            
            if should_remind_onboarding:
                context_prompt += "\nNote: User is in the middle of onboarding. After addressing their casual question, " \
                                "gently remind them about continuing the onboarding process.\n"
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": context_prompt},
                    {"role": "user", "content": message}
                ],
                temperature=0.7,
                max_tokens=150
            )
            
            bot_response = response.choices[0].message.content
            logger.info(f"Generated response: '{bot_response}'")
            return bot_response
            
        except Exception as e:
            logger.error(f"Error processing message: {str(e)}")
            return "I apologize, but I encountered an error processing your message. Could you please try again?"

    async def process_onboarding_response(self, message: str, field: str) -> Tuple[bool, str]:
        """Process a user's response to an onboarding prompt and extract relevant information.
        
        Args:
            message: The user's message
            field: The current onboarding field being processed
            
        Returns:
            Tuple[bool, str]: (is_valid, processed_value)
            - is_valid: Whether the response contains valid information for the field
            - processed_value: The extracted/processed value for the field
        """
        try:
            logger.info(f"Processing onboarding response for field '{field}': '{message}'")
            
            # Build the system prompt based on the field
            field_prompt = ONBOARDING_PROMPTS[field]
            system_prompt = (
                f"You are processing a response to the onboarding question: {field_prompt['question']}\n"
                f"Extract the relevant information for the '{field}' field.\n"
                "If the response doesn't contain valid information, return 'INVALID'.\n"
                "Keep extracted information concise but meaningful.\n"
                "For name field, extract just the name.\n"
                "For other fields, extract key points in a clear, concise format."
            )
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message}
                ],
                temperature=0.3,  # Lower temperature for more focused extraction
                max_tokens=150
            )
            
            processed_value = response.choices[0].message.content.strip()
            is_valid = processed_value != "INVALID"
            
            if is_valid:
                logger.info(f"Successfully extracted information for {field}: {processed_value}")
            else:
                logger.warning(f"Could not extract valid information for {field} from: {message}")
            
            return is_valid, processed_value
            
        except Exception as e:
            logger.error(f"Error processing onboarding response: {str(e)}")
            return False, "Error processing response"