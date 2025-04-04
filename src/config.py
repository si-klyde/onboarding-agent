import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def get_env_var(name, default=None):
    """Get an environment variable with a default value."""
    value = os.getenv(name)
    return default if value is None else value

# Helper function to clean comments from env variables
def clean_env_value(value, default=None):
    """Remove comments and whitespace from environment variable values."""
    if value is None:
        return default
    # Split by # and take the first part, then strip whitespace
    cleaned = value.split('#')[0].strip()
    return cleaned if cleaned else default

# API Keys
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROK_API_KEY = os.getenv("GROK_API_KEY")

# Vector Database Configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

# Grok Configuration
GROK_MODEL = os.getenv("GROK_MODEL")

# Google Sheets Configuration
GOOGLE_SHEETS_SPREADSHEET_ID = os.getenv("GOOGLE_SHEETS_SPREADSHEET_ID")
GOOGLE_SHEETS_CREDENTIALS_FILE = os.getenv("GOOGLE_SHEETS_CREDENTIALS_FILE", "credentials.json") 
GOOGLE_SHEETS_SHEET_NAME = os.getenv("GOOGLE_SHEETS_SHEET_NAME", "Onboarding Data")
# Clean comment from value before converting
raw_interval = os.getenv("GSHEETS_EXPORT_INTERVAL_SECONDS", str(60 * 60 * 3))
GSHEETS_EXPORT_INTERVAL_SECONDS = int(clean_env_value(raw_interval, 60 * 60 * 3))
raw_threshold = os.getenv("INACTIVE_HOURS_THRESHOLD", "6")
INACTIVE_HOURS_THRESHOLD = int(clean_env_value(raw_threshold, 6))

# PostgreSQL Configuration
POSTGRES_HOST = os.getenv("POSTGRES_HOST")
POSTGRES_PORT = os.getenv("POSTGRES_PORT")
POSTGRES_USER = os.getenv("POSTGRES_USER")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD")
POSTGRES_DB = os.getenv("POSTGRES_DB")

# Application Settings
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
# Clean potential inline comments before converting
raw_timeout = os.getenv("CONVERSATION_TIMEOUT_MINUTES", "15")
CONVERSATION_TIMEOUT_MINUTES = int(raw_timeout.split('#')[0].strip())
raw_threshold = os.getenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.60")
SEMANTIC_SIMILARITY_THRESHOLD = float(raw_threshold.split('#')[0].strip())

# Persona Configuration
BOT_PERSONA = os.getenv("BOT_PERSONA", "friendly_professional")

# Development Settings
DEBUG_MODE = os.getenv("DEBUG_MODE", "false").lower() == "true"

# OpenAI Model Specific - As per user instructions
OPENAI_MODEL = "gpt-4o-mini"

# Database URL for SQLAlchemy (example)
DATABASE_URL = f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
ASYNC_DATABASE_URL = f"postgresql+asyncpg://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"

# Validate essential configuration
_REQUIRED_VARS = [
    "TELEGRAM_BOT_TOKEN", "OPENAI_API_KEY", "PINECONE_API_KEY",
    "PINECONE_ENVIRONMENT", "PINECONE_INDEX_NAME",
    "POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_USER",
    "POSTGRES_PASSWORD", "POSTGRES_DB"
]

missing_vars = [var for var in _REQUIRED_VARS if not globals().get(var)]
if missing_vars:
    raise ValueError(f"Missing required environment variables: {', '.join(missing_vars)}")

print("Configuration loaded successfully.")
# You can add more sophisticated validation or logging here if needed 