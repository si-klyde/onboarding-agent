import logging
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
import os
from dotenv import load_dotenv

from .models import Base
from .config import DATABASE_URL

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

def create_database():
    """Create the database if it doesn't exist"""
    try:
        # Extract database name from DATABASE_URL
        db_name = DATABASE_URL.split('/')[-1]
        logger.info(f"🔄 Checking database existence: {db_name}")
        
        # Create connection URL for postgres database using environment variables
        postgres_url = f"postgresql://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}@{os.getenv('POSTGRES_HOST')}:{os.getenv('POSTGRES_PORT')}/postgres"
        
        # Create connection to default postgres database with autocommit
        logger.debug("📊 Creating connection to postgres database")
        engine = create_engine(postgres_url, isolation_level='AUTOCOMMIT')
        
        with engine.connect() as conn:
            # Check if database exists
            result = conn.execute(text(f"SELECT 1 FROM pg_database WHERE datname = '{db_name}'"))
            if not result.scalar():
                # Create database
                logger.info(f"🔄 Creating new database: {db_name}")
                conn.execute(text(f"CREATE DATABASE {db_name}"))
                logger.info(f"✅ Successfully created database: {db_name}")
            else:
                logger.info(f"✅ Database {db_name} already exists")
                
    except SQLAlchemyError as e:
        logger.error(f"❌ Failed to create database: {str(e)}")
        raise
    finally:
        logger.debug("📊 Closing postgres connection")

def init_db():
    """Initialize the database by creating all tables"""
    try:
        logger.info("🔄 Starting database initialization process")
        
        # Create database if it doesn't exist
        create_database()
        
        # Create engine for the application database
        logger.debug("📊 Creating application database engine")
        engine = create_engine(DATABASE_URL)
        
        # Create all tables
        logger.info("🔄 Creating database tables")
        Base.metadata.create_all(bind=engine)
        logger.info("✅ Database tables created/verified successfully")
        
        return engine
        
    except SQLAlchemyError as e:
        logger.error(f"❌ Failed to create database tables: {str(e)}")
        raise
    finally:
        logger.info("✅ Database initialization process completed") 