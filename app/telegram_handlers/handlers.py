import logging
from telegram import Update
from telegram.ext import ContextTypes
from ..openai_client.client import OpenAIClient

logger = logging.getLogger(__name__)

class TelegramHandlers:
    def __init__(self, openai_client: OpenAIClient):
        self.openai_client = openai_client

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Send a message when the command /start is issued."""
        user = update.effective_user
        logger.info(f"👋 New user started: {user.first_name} (ID: {user.id})")
        
        await update.message.reply_text(
            f'Hi {user.first_name}! I am the Growgami Onboarding Bot. '
            'I can help guide you through our onboarding process. '
            'Just send me a message and I\'ll help you get started!'
        )

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Send a message when the command /help is issued."""
        user = update.effective_user
        logger.info(f"❓ Help requested by: {user.first_name} (ID: {user.id})")
        
        await update.message.reply_text(
            'I am here to help guide you through the Growgami onboarding process. '
            'Just send me a message and I\'ll help you get started!'
        )

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle incoming messages and process them with OpenAI."""
        try:
            # Get the user's message and info
            user_message = update.message.text
            user = update.effective_user
            logger.info(f"📨 Received message from {user.first_name} (ID: {user.id}): '{user_message}'")
            
            # Detect intent
            intent = await self.openai_client.detect_intent(user_message)
            
            # Process message based on intent
            bot_response = await self.openai_client.process_message(
                user_message,
                is_onboarding=(intent == "onboarding-related")
            )
            
            # Send the response back to the user
            await update.message.reply_text(bot_response)
            
        except Exception as e:
            logger.error(f"❌ Error processing message: {e}")
            await update.message.reply_text(
                "I apologize, but I encountered an error processing your message. "
                "Please try again later."
            ) 