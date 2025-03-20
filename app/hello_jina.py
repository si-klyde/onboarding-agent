import os
import logging
from dotenv import load_dotenv
from telegram.ext import Application, CommandHandler, MessageHandler, filters
from .openai_client.client import OpenAIClient
from .telegram_handlers.handlers import TelegramHandlers
from .database.models import init_db, create_database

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

def main():
    """Start the bot."""
    try:
        # Initialize database
        logger.info("🗄️ Initializing database...")
        create_database()  # Create database if it doesn't exist
        init_db()  # Create tables if they don't exist
        logger.info("✅ Database initialized successfully")

        # Get and verify Telegram token
        token = os.getenv('TELEGRAM_BOT_TOKEN')
        if not token:
            logger.error("❌ No Telegram token found in environment variables!")
            raise ValueError("TELEGRAM_BOT_TOKEN is required")

        logger.info(f"🔑 Using Telegram token: {token[:5]}...{token[-5:]}")
        
        # Initialize Telegram handlers
        telegram_handlers = TelegramHandlers(openai_client)
        
        # Create the Application and pass it your bot's token
        logger.info("🔄 Initializing Telegram bot...")
        application = Application.builder().token(token).build()

        # Add handlers
        application.add_handler(CommandHandler("start", telegram_handlers.start))
        application.add_handler(CommandHandler("help", telegram_handlers.help_command))
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, telegram_handlers.handle_message))

        # Start the Bot
        logger.info("🚀 Bot is starting up...")
        application.run_polling()
        
    except Exception as e:
        logger.error(f"❌ Failed to start bot: {str(e)}")
        raise

if __name__ == '__main__':
    main()
