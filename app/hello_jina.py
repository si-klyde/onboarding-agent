import os
import logging
import asyncio
import signal
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters
from .openai_client.client import OpenAIClient
from .telegram_handlers.handlers import TelegramHandlers
from .database.client import DatabaseClient
from .database.models import init_db, create_database, get_db
from .utils.vector_store import VectorStore
from pathlib import Path

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Initialize OpenAI client
openai_client = OpenAIClient(api_key=os.getenv('OPENAI_API_KEY'))

async def shutdown(application: Application):
    """Handle graceful shutdown of the application."""
    logger.info("🛑 Initiating graceful shutdown...")
    try:
        await application.stop()
        logger.info("✅ Application stopped successfully")
    except Exception as e:
        logger.error(f"❌ Error during shutdown: {e}")
    finally:
        await application.shutdown()
        logger.info("✅ Application shutdown complete")

def init_chroma_db():
    """Initialize ChromaDB and ensure the data directory exists."""
    try:
        # Ensure data directory exists
        chroma_path = os.getenv("CHROMA_DB_PATH", "./data/chroma_db")
        Path(chroma_path).mkdir(parents=True, exist_ok=True)
        
        # Initialize VectorStore (this will create the collection if it doesn't exist)
        logger.info("📚 Initializing ChromaDB...")
        vector_store = VectorStore()
        logger.info(f"✅ ChromaDB initialized successfully at {chroma_path}")
        return vector_store
    except Exception as e:
        logger.error(f"❌ Error initializing ChromaDB: {str(e)}")
        raise

def main():
    """Start the bot."""
    try:
        # Initialize database
        logger.info("🗄️ Initializing database...")
        create_database()  # Create database if it doesn't exist
        init_db()  # Create tables if they don't exist
        logger.info("✅ Database initialized successfully")

        # Initialize ChromaDB
        vector_store = init_chroma_db()

        # Get and verify Telegram token
        token = os.getenv('TELEGRAM_BOT_TOKEN')
        if not token:
            logger.error("❌ No Telegram token found in environment variables!")
            raise ValueError("TELEGRAM_BOT_TOKEN is required")

        logger.info(f"🔑 Using Telegram token: {token[:5]}...{token[-5:]}")
        
        # Initialize database client and clean up any duplicate conversations
        session = next(get_db())
        db_client = DatabaseClient(session)
        logger.info("🧹 Cleaning up duplicate conversations...")
        # db_client.cleanup_duplicate_conversations()  # Removed as not implemented yet
        
        # Initialize Telegram handlers with vector store and database client
        telegram_handlers = TelegramHandlers(openai_client, vector_store, db_client)
        
        # Create the Application and pass it your bot's token
        logger.info("🔄 Initializing Telegram bot...")
        application = Application.builder().token(token).build()

        # Add handlers
        application.add_handler(CommandHandler("start", telegram_handlers.start))
        application.add_handler(CommandHandler("help", telegram_handlers.help_command))
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, telegram_handlers.handle_message))

        # Set up signal handlers
        for sig in (signal.SIGTERM, signal.SIGINT):
            asyncio.get_event_loop().add_signal_handler(
                sig,
                lambda s=sig: asyncio.create_task(shutdown(application))
            )

        # Start the Bot
        logger.info("🚀 Bot is starting up...")
        application.run_polling(allowed_updates=Update.ALL_TYPES)
        
    except Exception as e:
        logger.error(f"❌ Failed to start bot: {str(e)}")
        raise

if __name__ == '__main__':
    main()
