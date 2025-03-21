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
            conversation = self.db.get_or_create_conversation(db_user.telegram_id)
            
            # Get conversation context and current state
            conversation_context = self.db.get_conversation_context(conversation.conversation_id)
            onboarding_progress = conversation_context.get("onboarding_progress", {})
            current_field = onboarding_progress.get("current_field")
            is_interrupted = onboarding_progress.get("is_interrupted", False)
            
            # Store user's message
            self.db.add_message(
                conversation_id=conversation.conversation_id,
                user_id=db_user.telegram_id,
                sender="user",
                content=user_message
            )
            
            # Get conversation history for context
            conversation_history = self.db.get_conversation_history(conversation.conversation_id, limit=10)
            formatted_history = []
            for msg in reversed(conversation_history):  # Oldest to newest
                formatted_history.append(f"{msg.sender}: {msg.content}")
            
            # Detect intent using conversation history
            intent = await self.openai_client.detect_intent(
                message=user_message,
                conversation_history=formatted_history
            )
            logger.info(f"Detected intent: {intent}")
            
            # Handle state transitions based on intent and current state
            if intent == "casual" and current_field:
                # User is in onboarding but asked something casual
                if not is_interrupted:
                    # First interruption - save state and mark as interrupted
                    self.db.update_interruption_state(
                        conversation_id=conversation.conversation_id,
                        is_interrupted=True,
                        last_onboarding_field=current_field
                    )
                    
                    # Process casual message but remind about onboarding
                    bot_response = await self.openai_client.process_message(
                        user_message,
                        is_onboarding=False,
                        conversation_context=conversation_context,
                        conversation_history=formatted_history,
                        should_remind_onboarding=True
                    )
                else:
                    # Already interrupted, continue casual conversation
                    bot_response = await self.openai_client.process_message(
                        user_message,
                        is_onboarding=False,
                        conversation_context=conversation_context,
                        conversation_history=formatted_history
                    )
            
            elif intent == "onboarding-related":
                if is_interrupted:
                    # Resume onboarding from last saved field
                    self.db.update_interruption_state(
                        conversation_id=conversation.conversation_id,
                        is_interrupted=False,
                        current_field=onboarding_progress["last_onboarding_field"]
                    )
                    current_field = onboarding_progress["last_onboarding_field"]
                
                # Process as onboarding message
                field = current_field or "name"  # Default to name if no current field
                if field in ONBOARDING_PROMPTS:
                    # Process the response and extract relevant information
                    is_valid, processed_value = await self.openai_client.process_onboarding_response(
                        message=user_message,
                        field=field
                    )
                    
                    if not is_valid:
                        bot_response = (
                            f"I couldn't quite understand your response for the {field} question. "
                            f"Could you please provide the information again? "
                            f"Remember, I'm asking: {ONBOARDING_PROMPTS[field]['question']}"
                        )
                    else:
                        # If this is the name field, update the user's name in the database
                        if field == "name":
                            db_user = self.db.get_or_create_user(
                                telegram_id=str(user.id),
                                username=user.username,
                                name=processed_value
                            )
                            logger.info(f"Updated user {user.id} name to: {processed_value}")
                        
                        # Update onboarding progress with processed value
                        updated_conv = self.db.update_onboarding_progress(
                            conversation_id=conversation.conversation_id,
                            field=field,
                            value=processed_value
                        )
                        
                        if not updated_conv:
                            logger.error(f"Failed to update onboarding progress for field {field}")
                            bot_response = "I apologize, but I encountered an error processing your response. Could you please try again?"
                        else:
                            bot_response = await self.openai_client.process_message(
                                user_message,
                                is_onboarding=True,
                                conversation_context=conversation_context,
                                conversation_history=formatted_history
                            )
                            
                            # Check if onboarding is complete after processing
                            if self.db.is_onboarding_complete(conversation.conversation_id):
                                self.db.complete_conversation(conversation.conversation_id)
                else:
                    logger.error(f"Invalid field {field} encountered in onboarding")
                    bot_response = "I apologize, but I encountered an error in the onboarding process. Let's start over."
                    # Reset to first field
                    self.db.update_interruption_state(
                        conversation_id=conversation.conversation_id,
                        is_interrupted=False,
                        current_field="name"
                    )
            
            else:
                # Handle regular casual conversation
                bot_response = await self.openai_client.process_message(
                    user_message,
                    is_onboarding=False,
                    conversation_context=conversation_context,
                    conversation_history=formatted_history
                )
            
            # Store bot's response
            self.db.add_message(
                conversation_id=conversation.conversation_id,
                user_id=db_user.telegram_id,
                sender="bot",
                content=bot_response
            )
            
            # Send the response back to the user
            await update.message.reply_text(bot_response)
            
            # Update user's last active time
            self.db.update_user_last_active(db_user.telegram_id)
            
        except Exception as e:
            logger.error(f"❌ Error processing message: {e}")
            await update.message.reply_text(
                "I apologize, but I encountered an error processing your message. Please try again."
            ) 