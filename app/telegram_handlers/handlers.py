import logging
from telegram import Update
from telegram.ext import ContextTypes
from ..openai_client.client import OpenAIClient
from ..database.client import DatabaseClient
from ..database.models import get_db, ConversationState
from ..prompts.onboarding import ONBOARDING_PROMPTS

logger = logging.getLogger(__name__)

class TelegramHandlers:
    def __init__(self, openai_client: OpenAIClient):
        self.openai_client = openai_client
        self.session = next(get_db())
        self.db = DatabaseClient(self.session)

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Send a message when the command /start is issued."""
        user = update.effective_user
        logger.info(f"👋 New user started: {user.first_name} (ID: {user.id})")
        
        # Create or get user in database
        db_user = self.db.get_or_create_user(
            telegram_id=str(user.id),
            username=user.username,
            name=user.first_name
        )
        
        # Create new conversation
        conversation = self.db.get_or_create_conversation(str(user.id))
        
        # Get first onboarding question
        next_question = self.db.get_next_onboarding_prompt(conversation.conversation_id)
        
        welcome_message = (
            f'Hi {user.first_name}! I am the Growgami Onboarding Bot. '
            'I can help guide you through our onboarding process. '
            f'{next_question if next_question else "Just send me a message and I\'ll help you get started!"}'
        )
        
        await update.message.reply_text(welcome_message)

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Send a message when the command /help is issued."""
        user = update.effective_user
        logger.info(f"❓ Help requested by: {user.first_name} (ID: {user.id})")
        
        # Update user's last active time
        self.db.update_user_last_active(str(user.id))
        
        # Get current conversation and onboarding progress
        conversation = self.db.get_user_active_conversation(str(user.id))
        if conversation:
            progress = self.db.get_onboarding_progress(conversation.conversation_id)
            next_question = self.db.get_next_onboarding_prompt(conversation.conversation_id)
            
            help_message = (
                'I am here to help guide you through the Growgami onboarding process. '
                f'{next_question if next_question else "Just send me a message and I\'ll help you get started!"}'
            )
        else:
            help_message = (
                'I am here to help guide you through the Growgami onboarding process. '
                'Just send me a message and I\'ll help you get started!'
            )
        
        await update.message.reply_text(help_message)

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle incoming messages and process them with OpenAI."""
        try:
            # Get the user's message and info
            user_message = update.message.text
            user = update.effective_user
            logger.info(f"📨 Received message from {user.first_name} (ID: {user.id}): '{user_message}'")
            
            # Get or create user and conversation
            db_user = self.db.get_or_create_user(
                telegram_id=str(user.id),
                username=user.username,
                name=user.first_name
            )
            conversation = self.db.get_or_create_conversation(str(user.id))
            
            # Store user's message
            self.db.add_message(
                conversation_id=conversation.conversation_id,
                user_id=str(user.id),
                sender="user",
                content=user_message
            )
            
            # Detect intent
            intent = await self.openai_client.detect_intent(user_message)
            
            # If this is an onboarding-related message, try to extract the answer
            if intent == "onboarding-related":
                # Get current onboarding question
                next_question = self.db.get_next_onboarding_prompt(conversation.conversation_id)
                if next_question:
                    # Find which field this question corresponds to
                    for field, prompt_data in ONBOARDING_PROMPTS.items():
                        if prompt_data["question"] == next_question:
                            # Update onboarding progress
                            self.db.update_onboarding_progress(
                                conversation_id=conversation.conversation_id,
                                field=field,
                                value=user_message
                            )
                            break
                    
                    # Check if onboarding is complete
                    if self.db.is_onboarding_complete(conversation.conversation_id):
                        self.db.complete_conversation(conversation.conversation_id)
            
            # Get conversation context for memory requirements
            conversation_context = self.db.get_conversation_context(conversation.conversation_id)
            
            # Process message based on intent and context
            bot_response = await self.openai_client.process_message(
                user_message,
                is_onboarding=(intent == "onboarding-related"),
                conversation_context=conversation_context
            )
            
            # Store bot's response
            self.db.add_message(
                conversation_id=conversation.conversation_id,
                user_id=str(user.id),
                sender="bot",
                content=bot_response
            )
            
            # Send the response back to the user
            await update.message.reply_text(bot_response)
            
            # Update user's last active time
            self.db.update_user_last_active(str(user.id))
            
        except Exception as e:
            logger.error(f"❌ Error processing message: {e}")
            await update.message.reply_text(
                "I apologize, but I encountered an error processing your message. "
                "Please try again later."
            ) 