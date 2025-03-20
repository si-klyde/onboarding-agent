import logging
from openai import OpenAI
from app.prompts.system import SYSTEM_PROMPTS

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
            logger.info(f"📊 Detected intent: {intent}")
            return intent
            
        except Exception as e:
            logger.error(f"Error in intent detection: {e}")
            return "casual"  # Default to casual on error

    async def process_message(self, message: str, is_onboarding: bool = False) -> str:
        """Process a message and return the bot's response."""
        try:
            context = "onboarding-related" if is_onboarding else "casual"
            logger.info(f"🔄 Processing {context} message")
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPTS["default"]},
                    {"role": "user", "content": f"This is a {context} message: {message}"}
                ],
                max_tokens=150
            )
            
            bot_response = response.choices[0].message.content
            logger.info(f"🤖 Bot's response: '{bot_response}'")
            return bot_response
            
        except Exception as e:
            logger.error(f"❌ Error processing message: {e}")
            raise