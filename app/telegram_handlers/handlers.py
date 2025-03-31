import logging
from telegram import Update
from telegram.ext import ContextTypes
from ..openai_client.client import OpenAIClient
from ..database.client import DatabaseClient
from ..database.models import get_db, ConversationStatus
from ..prompts.onboarding import ONBOARDING_FIELDS
from ..utils.context_builder import ContextBuilder
from ..utils.vector_store import VectorStore
from datetime import datetime

logger = logging.getLogger(__name__)

class TelegramHandlers:
    def __init__(self, openai_client: OpenAIClient, vector_store: VectorStore = None, db_client: DatabaseClient = None):
        self.openai_client = openai_client
        self.session = next(get_db())
        self.db = db_client or DatabaseClient(self.session)
        self.vector_store = vector_store or VectorStore()  # Use provided instance or create new
        self.context_builder = ContextBuilder(self.db)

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
        
        # Create new session
        session = self.db.get_or_create_session(str(user.id))
        
        # Get first onboarding question
        next_question = self.db.get_next_onboarding_prompt(session.id)
        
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
        
        # Get current session and build context
        session = self.db.get_user_active_session(str(user.id))
        if session:
            raw_context = self.db.get_session_context(session.id)
            unified_context = self.context_builder.build_context(raw_context)
            next_question = self.db.get_next_onboarding_prompt(session.id)
            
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
            
            # Get or create user and session
            db_user = self.db.get_or_create_user(
                telegram_id=str(user.id),
                username=user.username,
                name=user.first_name
            )
            session = self.db.get_or_create_session(db_user.telegram_id)
            
            # Get session context and build unified context
            raw_context = self.db.get_session_context(session.id)
            context_dict = await self.context_builder.build_context(raw_context)
            unified_context = self.context_builder.build_context_from_raw(context_dict)
            
            # Store user's message
            self.db.add_message(
                session_id=session.id,
                sender="user",
                content=user_message
            )
            
            # Process message for any onboarding information
            logger.info(f"🤔 Processing message: '{user_message[:50]}...'")
            current_field = unified_context.onboarding_progress.current_field
            if current_field:
                logger.info(f"🎯 Current field: {current_field}")
            
            # Only process user messages for onboarding information
            if user_message:  # This is a user message
                extracted_info = await self.openai_client.process_onboarding_response(
                    message=user_message,
                    context=unified_context,
                    fields_to_extract=[current_field] if current_field else None
                )
                
                if extracted_info:
                    logger.info(f"✨ Extracted: {', '.join(extracted_info.keys())}")
                    
                    # Update fields if information was extracted
                    for field_name, value in extracted_info.items():
                        # Check if onboarding is complete
                        is_complete = unified_context.onboarding_progress.completion_status.get("all_fields_gathered", False)
                        
                        # Only allow updates if:
                        # 1. Onboarding is not complete, or
                        # 2. Field is an array field (can have multiple values)
                        field_config = self.context_builder.get_field_config(field_name)
                        if not is_complete or (field_config and field_config.get("is_array", False)):
                            # Use database client to update the field
                            if self.db.update_onboarding_field(
                                session_id=session.id,
                                field_name=field_name,
                                field_value=value,
                                source="user",
                                confidence_score=0.9  # High confidence for direct statements
                            ):
                                logger.info(f"💾 Updated {field_name}")
                
                    # If we successfully updated the current field, move to the next field
                    if current_field and current_field in extracted_info:
                        next_field = self.context_builder.get_next_field(unified_context)
                        if next_field:
                            logger.info(f"⏭️ Next field: {next_field}")
                            self.db.update_session_metadata(
                                session_id=session.id,
                                metadata={"current_field": next_field}
                            )
                            next_question = self.db.get_next_onboarding_prompt(session.id)
                            logger.info(f"❓ Next question: {next_question}")
                        else:
                            logger.info("🎉 Onboarding complete!")
                            # Update metadata to indicate completion but keep session active
                            self.db.update_session_metadata(
                                session_id=session.id,
                                metadata={
                                    "current_field": None,
                                    "completion_status": {
                                        "all_fields_gathered": True,
                                        "completion_message_sent": False
                                    }
                                }
                            )
                            # Add a completion message to the context
                            completion_message = (
                                "Great! I've gathered all the required information for your onboarding. "
                                "Feel free to continue chatting with me - I'm always happy to learn more about you "
                                "and help with any questions you might have!"
                            )
                            self.db.add_message(
                                session_id=session.id,
                                sender="bot",
                                content=completion_message
                            )
                            await update.message.reply_text(completion_message)
                            return  # Return early to avoid duplicate messages
            else:
                logger.info("⏭️ Skipping extraction (bot message)")
            
            # Get context analysis
            logger.info("🔍 Checking context reference...")
            is_asking_about_context, referenced_fields, is_clarification, is_difficulty, should_query_grok = (
                await self.openai_client.is_asking_about_context(
                    message=user_message,
                    context=unified_context
                )
            )
            if is_asking_about_context:
                logger.info(f"📚 Referenced fields: {', '.join(referenced_fields)}")
            
            # Get additional context from Grok only if needed
            if should_query_grok:
                logger.info("🤖 Querying Grok for additional context...")
                try:
                    # Convert context to serializable format
                    serializable_context = {
                        "conversation_id": context_dict["conversation_id"],
                        "state": context_dict["state"].value if hasattr(context_dict["state"], "value") else str(context_dict["state"]),
                        "created_at": context_dict["created_at"].isoformat() if hasattr(context_dict["created_at"], "isoformat") else str(context_dict["created_at"]),
                        "updated_at": context_dict["updated_at"].isoformat() if hasattr(context_dict["updated_at"], "isoformat") else str(context_dict["updated_at"]),
                        "user": context_dict["user"],
                        "onboarding_progress": context_dict["onboarding_progress"],
                        "recent_messages": [
                            {
                                "message_id": msg["message_id"],
                                "sender": msg["sender"],
                                "content": msg["content"],
                                "timestamp": msg["timestamp"].isoformat() if hasattr(msg["timestamp"], "isoformat") else str(msg["timestamp"]),
                                "order_index": msg["order_index"]
                            }
                            for msg in context_dict["recent_messages"]
                        ]
                    }
                    
                    # Query Grok directly
                    grok_response = await self.db.knowledge_base.grok_client.query(
                        query=user_message,
                        context=serializable_context,
                        temperature=0.7,
                        max_tokens=1000
                    )
                    
                    if grok_response and grok_response.get("text"):
                        logger.info("✨ Received Grok response")
                        await self.context_builder.add_grok_response(unified_context, {
                            "id": f"grok_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(user_message)}",
                            "text": grok_response["text"],
                            "metadata": {
                                "source": "grok_api",
                                "query": user_message,
                                "timestamp": datetime.now().isoformat(),
                                "context": serializable_context
                            }
                        })
                except Exception as e:
                    logger.error(f"❌ Error getting Grok response: {str(e)}")
            else:
                logger.info("⏭️ Skipping Grok query - not needed for this message")
            
            # Generate conversational response
            logger.info("💭 Generating response...")
            bot_response = await self.openai_client.process_message(
                user_message,
                context=unified_context
            )
            
            # Store bot's response
            self.db.add_message(
                session_id=session.id,
                sender="bot",
                content=bot_response
            )
            
            # Send the response back to the user
            await update.message.reply_text(bot_response)
            
            # Update user's last active time
            self.db.update_user_last_active(db_user.telegram_id)
            
        except Exception as e:
            logger.error(f"❌ Error: {str(e)}")
            await update.message.reply_text(
                "I apologize, but I encountered an error processing your message. Please try again."
            ) 