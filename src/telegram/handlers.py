import logging
import asyncio # Needed for potential buffer clearing
from telegram import Update
from telegram.ext import ContextTypes
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Optional
from telegram.constants import ChatAction # Import ChatAction
import io # For handling audio bytes in memory
from ..openai.client import get_openai_client # Need OpenAI client here

# Configure logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Import database utilities and CRUD functions using relative imports
from ..utils.database import get_async_db
from ..memory import crud
from ..memory.models import SenderType, ConversationStatus

# Import core components using relative imports
from ..core.context_builder import ContextBuilder
from ..core.onboarding_prompts import ONBOARDING_FIELDS_MAP, ONBOARDING_FIELD_ORDER
from ..openai.field_scoring import score_message_against_fields
from ..openai.response_generation import generate_response
from ..openai.answer_extraction import extract_answer

# Import knowledge components using relative imports
from ..knowledge.vector_store import VectorStore, SearchResult
from ..utils.grok_client import GrokClient
from ..openai.knowledge_query_decision import should_query_knowledge
from ..openai.query_refinement import create_first_principle_query

# --- Constants ---
MESSAGE_BUFFER_DELAY = 8.0 # Seconds to wait for consecutive messages

# --- Job Queue Callback ---
async def _process_buffered_messages(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Processes messages buffered for a specific chat after a delay."""
    job_data = context.job.data
    chat_id = job_data["chat_id"]
    user_id = job_data["user_id"]
    
    # Retrieve buffer and last user info safely
    message_buffer = context.chat_data.pop('message_buffer', [])
    telegram_user = context.chat_data.pop('last_user', None)
    # Clear the job reference from chat_data
    context.chat_data.pop('processing_job_name', None)

    if not message_buffer or not telegram_user:
        logger.warning(f"Processing job ran for chat {chat_id} but found no buffer or user. Skipping.")
        return

    combined_message = "\n".join(message_buffer)
    logger.info(f"Processing buffered messages for user {user_id} in chat {chat_id}: '{combined_message[:100]}...'")

    session_id = None
    cb = None
    final_response_text = "Hmm, something went wrong processing that."
    retrieved_knowledge: Optional[str] = None # Variable to hold RAG/Grok result
    
    async with get_async_db() as db:
        try:
            # --- DB Ops: User, Session, Add Combined User Message ---
            user = await crud.get_or_create_user(db, telegram_user)
            session = await crud.get_latest_session(db, user.telegram_id)
            if not session:
                logger.info(f"No session found for user {user_id}. Creating new one.")
                session = await crud.create_session(db, user.telegram_id)
            else:
                logger.info(f"Using existing session {session.id} (Status: {session.status}) for user {user_id}.")
                
            session_id = session.id
            await crud.add_message(db, session.id, SenderType.USER, combined_message)
            logger.info(f"Combined user message saved for session {session_id}.")

            # --- Context Building --- 
            cb = ContextBuilder(db, session_id)
            await cb.build()
            initial_filled_fields, initial_pending_fields = cb.get_onboarding_status()
            current_target_field_id = initial_pending_fields[0] if initial_pending_fields else None

            # --- Score Message (for onboarding fields) --- 
            matched_field_id = None
            if ONBOARDING_FIELD_ORDER:
                matched_field_id = await score_message_against_fields(cb, combined_message, ONBOARDING_FIELD_ORDER)
                
            # --- Process Score, Extract Answer, Update State (for onboarding fields) --- 
            processed_field_id = None
            extraction_result = None
            is_refusal = False
            
            if matched_field_id:
                # Result can be: extracted answer string, "[USER_REFUSED]", or None
                extraction_result = await extract_answer(cb, combined_message, matched_field_id)

                if extraction_result == "[USER_REFUSED]":
                    if matched_field_id in initial_pending_fields:
                        field_value_to_save = "[SKIPPED]"
                        await crud.update_onboarding_field(db, session_id, matched_field_id, field_value_to_save)
                        cb.onboarding_data[matched_field_id] = field_value_to_save
                        logger.info(f"User skipped field '{matched_field_id}'. Marked in DB.")
                        processed_field_id = matched_field_id
                        is_refusal = True # Keep flag for now, though LLM gets full result
                    else:
                        logger.warning(f"User tried to refuse non-pending field '{matched_field_id}'. Ignoring.")
                        # Let extraction_result = "[USER_REFUSED]" pass to generate_response
                        
                elif extraction_result is not None: # Valid answer extracted
                    field_value_to_save = extraction_result.strip()
                    await crud.update_onboarding_field(db, session_id, matched_field_id, field_value_to_save)
                    cb.onboarding_data[matched_field_id] = field_value_to_save
                    logger.info(f"Successfully extracted and updated field '{matched_field_id}'.")
                    processed_field_id = matched_field_id
                
                else: # Extraction returned None
                    logger.warning(f"No answer or refusal extracted for matched field '{matched_field_id}'. Treating as no match for state update.")
                    # processed_field_id remains None, extraction_result is None
            else:
                 logger.info(f"Message did not match any field (or scoring failed).")
                 # processed_field_id remains None, extraction_result is None

            # --- Knowledge Retrieval Decision & Query --- 
            retrieved_knowledge = None
            # Always check if knowledge query is warranted, regardless of onboarding match
            if await should_query_knowledge(cb, combined_message):
                logger.info("Knowledge query warranted based on LLM decision.")
                refined_query = await create_first_principle_query(cb, combined_message)
                # Check if refinement produced a query
                if refined_query:
                    try:
                        vector_store = VectorStore()
                        search_results, needs_grok = await vector_store.query_knowledge_base(
                            query=refined_query, 
                            n_results=1 
                        )
                        
                        if not needs_grok and search_results:
                            retrieved_knowledge = search_results[0].content
                            logger.info(f"Retrieved relevant knowledge from VectorStore.")
                        elif needs_grok:
                            logger.info("No relevant results from VectorStore, querying Grok...")
                            grok_client = GrokClient()
                            grok_response_data = await grok_client.query(query=refined_query)
                            
                            if grok_response_data:
                                retrieved_knowledge = grok_response_data.get("text")
                                logger.info(f"Retrieved knowledge from Grok.")
                                # Use refined_query for upserting
                                asyncio.create_task(vector_store.upsert_grok_response(refined_query, grok_response_data))
                            else:
                                logger.warning("Grok query failed or returned no usable data.")
                        else:
                             logger.info("VectorStore search returned no results, and Grok not needed based on relevance.")
                             
                    except Exception as knowledge_err:
                         logger.error(f"Error during knowledge retrieval: {knowledge_err}", exc_info=True)
                         retrieved_knowledge = None
                else:
                    logger.info("Query refinement resulted in None, skipping knowledge retrieval.")
            else:
                 logger.info("Knowledge query deemed unnecessary by LLM decision.")

            # --- Determine Next Step & Generate Response via LLM ---
            final_response_text = await generate_response(
                context_builder=cb, 
                matched_field_id=matched_field_id, 
                extraction_result=extraction_result, 
                current_target_field_id=current_target_field_id,
                last_user_message=combined_message,
                retrieved_knowledge=retrieved_knowledge 
            )
            
            # --- Update Session Status if Onboarding Just Completed ---
            # Check based on cb's state AFTER potential updates
            if not cb.get_next_pending_field() and session.status != ConversationStatus.COMPLETED:
                 # Check if it *was* pending before this turn to confirm completion *now*
                 if current_target_field_id is not None: 
                    logger.info(f"Onboarding seems complete for session {session_id}. Marking session as COMPLETED.")
                    session.status = ConversationStatus.COMPLETED
                    db.add(session) # Mark session for update

            # --- Add Bot Response to DB ---
            await crud.add_message(db, session.id, SenderType.BOT, final_response_text)
            logger.info(f"Added BOT response to session {session_id}.")

        except Exception as e:
            logger.error(f"Error processing buffered message for user {user_id}, session {session_id}: {e}", exc_info=True)
            final_response_text = "Whoops, something went wrong on my end. Could you try that again?"
            try:
                # Try saving error response to DB
                if session_id:
                    async with get_async_db() as error_db:
                         await crud.add_message(error_db, session_id, SenderType.BOT, final_response_text)
            except Exception as db_err:
                 logger.error(f"Failed to save bot error message to DB: {db_err}")
            # Sending the response happens outside the DB block

    # --- Send Response --- (Outside the main DB transaction)
    try:
        await context.bot.send_message(chat_id=chat_id, text=final_response_text)
    except Exception as send_error:
        logger.error(f"Failed to send message to chat {chat_id}: {send_error}")


# --- Main Handlers ---
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Sends a welcome message when the /start command is issued."""
    user = update.effective_user
    user_id = str(user.id)
    chat_id = update.effective_chat.id
    logger.info(f"User {user_id} ({user.first_name}) started the bot in chat {chat_id}.")
    # Base text is handled by generate_response logic now
    final_response_text = "Error processing start command."
    session_id = None
    cb = None

    async with get_async_db() as db:
        try:
            user_db = await crud.get_or_create_user(db, user)
            session = await crud.get_latest_session(db, user_db.telegram_id)
            
            first_prompt_id = None # Keep track of the first/next question ID
            
            if not session:
                session = await crud.create_session(db, user_db.telegram_id)
                session_id = session.id
                logger.info(f"Created new session {session_id} for user {user_id}")
                cb = ContextBuilder(db, session.id)
                # Need to build context to find the first prompt ID
                await cb.build(include_messages=False, include_onboarding_status=True)
                first_prompt_id = cb.get_next_pending_field()
                
                # Generate response: New user, no match, target is first field
                final_response_text = await generate_response(
                    context_builder=cb, 
                    matched_field_id=None, 
                    extraction_result=None,
                    current_target_field_id=first_prompt_id,
                    last_user_message=None,
                    retrieved_knowledge=None
                )
                # Save the bot's first message
                await crud.add_message(db, session.id, SenderType.BOT, final_response_text)
            else:
                session_id = session.id
                logger.info(f"User {user_id} already has active session {session_id}")
                cb = ContextBuilder(db, session.id)
                await cb.build() # Build full context for returning user
                first_prompt_id = cb.get_next_pending_field() # Get the next field for them
                
                # Generate response: Returning user, no match, target is next field
                final_response_text = await generate_response(
                    context_builder=cb, 
                    matched_field_id=None, 
                    extraction_result=None,
                    current_target_field_id=first_prompt_id,
                    last_user_message=None,
                    retrieved_knowledge=None
                )
                # Optionally save this welcome back message?
                # await crud.add_message(db, session.id, SenderType.BOT, final_response_text)

        except Exception as e:
            logger.error(f"Database error during /start for user {user_id}: {e}", exc_info=True)
            # Use a generic error message, as context might be unavailable
            final_response_text = "Sorry, there was an issue setting up your profile. Please try again later."
            # Attempt to save bot error message if session_id is known (might fail if session rolled back)
            if session_id:
                try:
                    async with get_async_db() as error_db:
                         await crud.add_message(error_db, session_id, SenderType.BOT, final_response_text)
                except Exception as db_err:
                    logger.error(f"Failed to save bot error message to DB during start: {db_err}")
            # Ensure response is sent even if DB save fails
            await update.message.reply_html(final_response_text)
            return

    # Send the final response
    await update.message.reply_html(final_response_text)

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Buffers incoming text messages, sends typing action after a brief delay, and schedules processing."""
    if not update.message or not update.message.text:
        logger.warning("handle_message received non-text message, ignoring.")
        return 
    
    message_text = update.message.text
    await _buffer_and_schedule_processing(message_text, update, context)

async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handles voice messages: downloads, transcribes, and buffers the text."""
    if not update.message or not update.message.voice:
        logger.warning("handle_voice called without voice message.")
        return

    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    logger.info(f"Received voice message from user {user_id} in chat {chat_id}.")

    # Send typing indicator while processing voice
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    voice = update.message.voice
    try:
        # Download the voice file into memory
        voice_file = await voice.get_file()
        file_content_bytearray = await voice_file.download_as_bytearray()
        # Convert bytearray to a file-like object for OpenAI client
        audio_file_object = io.BytesIO(file_content_bytearray)
        audio_file_object.name = f"voice_message_{voice.file_unique_id}.oga" # OpenAI needs a filename

        logger.info(f"Downloaded voice file (size: {len(file_content_bytearray)} bytes), sending to OpenAI Whisper...")
        
        openai_client = get_openai_client()
        if not openai_client:
             logger.error("OpenAI client not available for transcription.")
             # Maybe inform the user?
             # await update.message.reply_text("Sorry, I can't process voice messages right now.")
             return

        # Call OpenAI Whisper API
        transcript = await openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file_object,
            response_format="text" # Request plain text
        )
        
        transcribed_text = transcript # Since response_format is text
        logger.info(f"Transcription result: '{transcribed_text[:100]}...'")

        if transcribed_text and isinstance(transcribed_text, str) and transcribed_text.strip():
            # If transcription successful, buffer it like a text message
            await _buffer_and_schedule_processing(transcribed_text.strip(), update, context)
        else:
            logger.warning("Transcription returned empty or invalid text.")
            # Optionally inform user?
            # await update.message.reply_text("Sorry, I couldn't understand the audio.")

    except Exception as e:
        logger.error(f"Error handling voice message: {e}", exc_info=True)
        # Optionally inform user?
        # await update.message.reply_text("Sorry, there was an error processing your voice message.")

async def _buffer_and_schedule_processing(message_text: str, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Common logic to buffer text and schedule the processing job."""
    telegram_user = update.effective_user
    chat_id = update.effective_chat.id
    user_id = str(telegram_user.id)
    current_job_name = f'process-{chat_id}'

    logger.debug(f"Buffering text from {user_id} in chat {chat_id}: '{message_text[:50]}...'")
    
    # Send typing indicator (moved here from handle_message)
    await asyncio.sleep(1) # Keep the delay before typing
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    # Initialize buffer if not present
    if 'message_buffer' not in context.chat_data:
        context.chat_data['message_buffer'] = []
    
    context.chat_data['message_buffer'].append(message_text)
    context.chat_data['last_user'] = telegram_user 

    # Remove existing job
    if 'processing_job_name' in context.chat_data:
        current_jobs = context.job_queue.get_jobs_by_name(context.chat_data['processing_job_name'])
        for job in current_jobs:
            job.schedule_removal()
        context.chat_data.pop('processing_job_name', None)

    # Schedule new job
    job_context_data = {"chat_id": chat_id, "user_id": user_id}
    new_job = context.job_queue.run_once(
        _process_buffered_messages, 
        MESSAGE_BUFFER_DELAY, 
        chat_id=chat_id, 
        name=current_job_name,
        data=job_context_data
    )
    context.chat_data['processing_job_name'] = new_job.name
    logger.debug(f"Scheduled processing job: {new_job.name} for chat {chat_id}")

async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log Errors caused by Updates."""
    logger.error(f"Update {update} caused error {context.error}", exc_info=context.error)

print("Telegram handlers updated with voice message handling.") 