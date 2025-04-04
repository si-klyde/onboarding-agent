import logging
import sys
import psycopg2
from psycopg2 import sql
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

print(f"--- Running with Python: {sys.executable} ---")

from telegram.ext import Application, CommandHandler, MessageHandler, filters

# Use relative imports for running as a module
from . import config
from .utils import database
from .telegram import handlers
from .utils.gsheets_scheduler import setup_export_scheduler

# Configure logging based on config
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=getattr(logging, config.LOG_LEVEL.upper(), logging.INFO),
)
logger = logging.getLogger(__name__)

def ensure_database_exists():
    """Connects to the default PostgreSQL database and creates the target database if it doesn't exist."""
    target_db_name = config.POSTGRES_DB
    conn = None
    try:
        # Connect to the default 'postgres' database first
        logger.info(f"Connecting to default 'postgres' database to check for '{target_db_name}'...")
        conn = psycopg2.connect(
            host=config.POSTGRES_HOST,
            port=config.POSTGRES_PORT,
            user=config.POSTGRES_USER,
            password=config.POSTGRES_PASSWORD,
            dbname='postgres' # Standard default database
        )
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)  # Needed for CREATE DATABASE

        with conn.cursor() as cur:
            # Check if the target database exists
            cur.execute(sql.SQL("SELECT 1 FROM pg_database WHERE datname = %s"), (target_db_name,))
            exists = cur.fetchone()
            if not exists:
                logger.info(f"Database '{target_db_name}' does not exist. Attempting to create...")
                try:
                    # Use sql.Identifier for safe quoting of the database name
                    cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db_name)))
                    logger.info(f"Database '{target_db_name}' created successfully.")
                except psycopg2.Error as create_err:
                    logger.error(f"Failed to create database '{target_db_name}'. Error: {create_err}")
                    logger.error("Please ensure the user '{}' has CREATEDB privileges or create the database manually.".format(config.POSTGRES_USER))
                    # Optionally raise the error to stop the application
                    # raise create_err
            else:
                logger.info(f"Database '{target_db_name}' already exists.")

    except psycopg2.OperationalError as e:
        logger.error(f"Could not connect to PostgreSQL server at {config.POSTGRES_HOST}:{config.POSTGRES_PORT} as user '{config.POSTGRES_USER}'. Is the server running and accessible? Error: {e}")
        # Consider raising the error or exiting if connection fails
        raise e
    except Exception as e:
        logger.error(f"An unexpected error occurred during database check/creation: {e}", exc_info=True)
        raise e
    finally:
        if conn:
            conn.close()
            logger.debug("Closed connection to 'postgres' database.")

def main() -> None:
    """Start the bot."""
    logger.info("Starting bot...")

    # --- Ensure Database Exists --- 
    try:
        ensure_database_exists()
    except Exception as e:
        logger.error(f"Database check/creation failed. Cannot proceed. Error: {e}")
        return # Exit if we can't ensure the DB exists

    # --- Database Initialization (Tables) ---
    # This should now connect to the newly ensured target database
    try:
        logger.info(f"Initializing tables in database '{config.POSTGRES_DB}'...")
        database.init_db()
    except Exception as e:
        logger.error(f"Database table initialization failed: {e}", exc_info=True)
        # Decide if you want to exit or continue without DB guarantees
        return # Exit if table init fails

    # --- Telegram Bot Setup ---
    if not config.TELEGRAM_BOT_TOKEN:
        logger.error("Telegram Bot Token not found in environment variables!")
        return

    # Create the Application and pass it your bot's token.
    application = Application.builder().token(config.TELEGRAM_BOT_TOKEN).build()

    # --- Register Handlers ---
    # On different commands - answer in Telegram
    application.add_handler(CommandHandler("start", handlers.start))

    # On non-command i.e message - handle the message from Telegram
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handlers.handle_message))

    # Add handler for voice messages
    application.add_handler(MessageHandler(filters.VOICE, handlers.handle_voice))

    # Error handler
    application.add_error_handler(handlers.error_handler)
    
    # --- Set up Google Sheets Export Scheduler ---
    # Default is every 3 hours, customize via env var if needed
    export_interval = config.GSHEETS_EXPORT_INTERVAL_SECONDS
    if setup_export_scheduler(application, export_interval):
        logger.info(f"Google Sheets export scheduler set up with interval: {export_interval} seconds")
    else:
        logger.warning("Failed to set up Google Sheets export scheduler")

    # --- Start the Bot ---
    logger.info("Bot polling started.")
    # Run the bot until the user presses Ctrl-C
    application.run_polling()
    logger.info("Bot stopped.")

if __name__ == "__main__":
    main()
