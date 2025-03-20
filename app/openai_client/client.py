import logging
from openai import OpenAI
from app.prompts.system import SYSTEM_PROMPTS
from app.prompts.onboarding import ONBOARDING_PROMPTS, get_next_prompt
from typing import Optional, Dict

logger = logging.getLogger(__name__)

class OpenAIClient:
    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
        self.model = "gpt-4o-mini"

    async def detect_intent(self, message: str) -> str:
        """Detect if the message is onboarding-related or casual conversation."""
        try:
            logger.info(f"🤔 Analyzing message intent: '{message}'")
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPTS["intent_detection"]},
                    {"role": "user", "content": message}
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

    async def process_message(self, message: str, is_onboarding: bool = False, conversation_context: Optional[Dict] = None) -> str:
        """Process a message and return a response."""
        try:
            # Detect primary intent
            intent = await self.detect_intent(message)
            logger.info(f"📊 Primary Intent Detection: '{message}' → {intent}")
            logger.info(f"💭 Reasoning: {intent}")

            # Determine context based on intent
            context = "onboarding-related" if is_onboarding else "casual"
            logger.info(f"🔄 Processing {context} message")

            # Analyze memory requirements
            memory_types = await self.detect_memory_requirements(message, is_onboarding)
            logger.info(f"📚 Memory Requirements: '{message}' → {memory_types}")
            logger.info(f"💭 Reasoning: {','.join(memory_types)}")

            # Build context prompt based on memory requirements
            context_prompt = SYSTEM_PROMPTS["default"] + "\n\n"
            
            if is_onboarding and conversation_context:
                current_field = conversation_context.get('current_field')
                next_prompt = get_next_prompt(current_field)
                if next_prompt:
                    context_prompt += f"Current onboarding question: {next_prompt['question']}\n"
                    context_prompt += f"Purpose: {next_prompt['why']}\n\n"
            
            if 'long_term' in memory_types and conversation_context:
                if conversation_context.get('user_name'):
                    context_prompt += f"The user's name is {conversation_context['user_name']}. "
                if conversation_context.get('onboarding_progress'):
                    context_prompt += f"The user's onboarding progress: {conversation_context['onboarding_progress']}. "
            
            if 'short_term' in memory_types and conversation_context and conversation_context.get('recent_messages'):
                context_prompt += "Recent conversation context:\n"
                for msg in conversation_context['recent_messages'][-3:]:  # Last 3 messages
                    context_prompt += f"- {msg}\n"

            # Add the current message
            context_prompt += f"\nUser message: {message}"

            # Generate response
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": context_prompt}
                ],
                temperature=0.7,
                max_tokens=150
            )
            
            bot_response = response.choices[0].message.content
            logger.info(f"🤖 Bot's response: '{bot_response}'")
            return bot_response

        except Exception as e:
            logger.error(f"❌ Error processing message: {str(e)}")
            return "I apologize, but I encountered an error processing your message. Could you please try again?"