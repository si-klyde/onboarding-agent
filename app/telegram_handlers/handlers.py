import logging
from telegram import Update
from telegram.ext import ContextTypes
from ..openai_client.client import OpenAIClient
from ..database.client import DatabaseClient
from ..database.models import get_db, ConversationState
from ..prompts.onboarding import ONBOARDING_FIELDS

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
            
            # Get conversation context and history
            conversation_context = self.db.get_conversation_context(conversation.conversation_id)
            conversation_history = self.db.get_conversation_history(conversation.conversation_id, limit=10)
            formatted_history = []
            for msg in reversed(conversation_history):  # Oldest to newest
                formatted_history.append(f"{msg.sender}: {msg.content}")
            
            # Store user's message
            self.db.add_message(
                conversation_id=conversation.conversation_id,
                user_id=db_user.telegram_id,
                sender="user",
                content=user_message
            )
            
            # Process message for any onboarding information
            logger.info("🔍 Processing message for onboarding information...")
            current_field = conversation_context.get("current_field")
            extracted_info = await self.openai_client.process_onboarding_response(
                message=user_message,
                conversation_context=conversation_context,
                fields_to_extract=[current_field] if current_field else None  # Focus on current field
            )
            logger.info(f"📝 Extracted information: {extracted_info}")
            
            # Update any extracted information
            if extracted_info:
                logger.info(f"✏️ Updating onboarding information: {extracted_info}")
                for field, value in extracted_info.items():
                    # Check if value is different from what's already stored
                    current_value = conversation_context.get("onboarding_progress", {}).get(field)
                    if current_value == value:
                        logger.info(f"⏭️ Skipping field {field} as value '{value}' is already stored")
                        continue
                        
                    # Special handling for name field
                    if field == "name":
                        logger.info(f"👤 Found name field with value: {value}")
                        # Update user table if name is different
                        if db_user.name != value:
                            db_user = self.db.get_or_create_user(
                                telegram_id=str(user.id),
                                username=user.username,
                                name=value
                            )
                            logger.info(f"✅ Updated user {user.id} name to: {value}")
                    
                    # Update field in onboarding progress
                    logger.info(f"📊 Updating field {field} with value: {value}")
                    self.db.update_onboarding_progress(
                        conversation_id=conversation.conversation_id,
                        field=field,
                        value=value
                    )
                
                # If we successfully updated the current field, move to the next field
                if current_field and current_field in extracted_info:
                    # Get the next field from the sequence
                    next_field = self.db.get_next_onboarding_field(conversation.conversation_id)
                    if next_field:
                        logger.info(f"🔄 Moving to next field: {next_field}")
                        # Update the current field in onboarding progress
                        self.db.update_onboarding_progress(
                            conversation_id=conversation.conversation_id,
                            field="current_field",
                            value=next_field
                        )
                        # Get the question for the next field
                        next_question = self.db.get_next_onboarding_prompt(conversation.conversation_id)
                        logger.info(f"📝 Next question will be: {next_question}")
                    else:
                        logger.info("✅ No more fields in sequence")
                        # Mark onboarding as complete
                        self.db.complete_conversation(conversation.conversation_id)
            else:
                logger.info("ℹ️ No information extracted from message")
            
            # Generate conversational response
            bot_response = await self.openai_client.process_message(
                user_message,
                is_onboarding=True,  # Always true since we're always gathering info
                conversation_context=conversation_context,
                conversation_history=formatted_history
            )
            
            # Check if user is asking about previous context using OpenAI
            logger.info("🔍 Checking if user is asking about previous context...")
            is_asking_about_context, referenced_fields, is_clarification, is_difficulty = await self.openai_client.is_asking_about_context(
                message=user_message,
                conversation_context=conversation_context
            )
            
            # Check if bot's response contains any onboarding information
            if is_asking_about_context:
                logger.info(f"✅ User is asking about context, checking bot response for onboarding information... Referenced fields: {referenced_fields}")
                logger.info(f"📝 Context details - Clarification: {is_clarification}, Difficulty: {is_difficulty}")
                
                # Only process bot response for referenced fields
                bot_extracted_info = await self.openai_client.process_onboarding_response(
                    message=bot_response,
                    conversation_context=conversation_context,
                    fields_to_extract=referenced_fields  # Only extract referenced fields
                )
                
                # Update any information from bot's response
                if bot_extracted_info:
                    logger.info(f"✏️ Updating onboarding information from bot response: {bot_extracted_info}")
                    for field, value in bot_extracted_info.items():
                        # Check if value is different from what's already stored
                        current_value = conversation_context.get("onboarding_progress", {}).get(field)
                        if current_value == value:
                            logger.info(f"⏭️ Skipping field {field} as value '{value}' is already stored")
                            continue
                            
                        # Special handling for name field
                        if field == "name":
                            logger.info(f"👤 Found name field in bot response: {value}")
                            # Update user table if name is different
                            if db_user.name != value:
                                db_user = self.db.get_or_create_user(
                                    telegram_id=str(user.id),
                                    username=user.username,
                                    name=value
                                )
                                logger.info(f"✅ Updated user {user.id} name to: {value}")
                        
                        # Update field in onboarding progress
                        logger.info(f"📊 Updating field {field} from bot response: {value}")
                        self.db.update_onboarding_progress(
                            conversation_id=conversation.conversation_id,
                            field=field,
                            value=value
                        )
            else:
                logger.info("ℹ️ User is not asking about context, skipping bot response processing")
            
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
            
            # Check if onboarding is complete
            if self.db.is_onboarding_complete(conversation.conversation_id):
                self.db.complete_conversation(conversation.conversation_id)
            
        except Exception as e:
            logger.error(f"❌ Error processing message: {e}")
            await update.message.reply_text(
                "I apologize, but I encountered an error processing your message. Please try again."
            ) 