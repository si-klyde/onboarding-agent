from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Text, ForeignKey, Enum, create_engine, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
from sqlalchemy.sql import func
from sqlalchemy.exc import SQLAlchemyError
import enum
import json
import logging

from .config import DATABASE_URL

# Configure logging
logger = logging.getLogger(__name__)

# Create SQLAlchemy base class
Base = declarative_base()

def create_database():
    """Create the database if it doesn't exist"""
    try:
        # Extract database name from DATABASE_URL
        db_name = DATABASE_URL.split('/')[-1]
        # Create connection to default postgres database with autocommit
        engine = create_engine(DATABASE_URL.rsplit('/', 1)[0] + '/postgres', isolation_level='AUTOCOMMIT')
        
        with engine.connect() as conn:
            # Check if database exists
            result = conn.execute(text(f"SELECT 1 FROM pg_database WHERE datname = '{db_name}'"))
            if not result.scalar():
                # Create database
                conn.execute(text(f"CREATE DATABASE {db_name}"))
                logger.info(f"✅ Created database: {db_name}")
            else:
                logger.info(f"✅ Database {db_name} already exists")
                
    except SQLAlchemyError as e:
        logger.error(f"❌ Failed to create database: {str(e)}")
        raise

# Create database if it doesn't exist
create_database()

# Create engine for the application database
try:
    engine = create_engine(DATABASE_URL)
    # Test the connection
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    logger.info("✅ Database connection successful")
except SQLAlchemyError as e:
    logger.error(f"❌ Failed to connect to database: {str(e)}")
    raise

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    """Initialize the database by creating all tables"""
    try:
        logger.info("🔄 Checking database tables...")
        # Get list of existing tables
        with engine.connect() as conn:
            existing_tables = conn.execute(text("""
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public'
            """)).fetchall()
            existing_table_names = [table[0] for table in existing_tables]
            
            # Get list of tables we want to create
            tables_to_create = Base.metadata.tables.keys()
            
            # Log which tables exist and which will be created
            for table in tables_to_create:
                if table in existing_table_names:
                    logger.info(f"✅ Table '{table}' already exists")
                else:
                    logger.info(f"📝 Will create table '{table}'")
        
        # Create any missing tables
        Base.metadata.create_all(bind=engine)
        logger.info("✅ Database tables check/creation completed")
    except SQLAlchemyError as e:
        logger.error(f"❌ Failed to create database tables: {str(e)}")
        raise

def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class ConversationState(enum.Enum):
    ACTIVE = "active"
    ARCHIVED = "archived"
    COMPLETED = "completed"

class User(Base):
    __tablename__ = 'users'

    telegram_id = Column(String(255), primary_key=True)
    name = Column(String(255))
    username = Column(String(255))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    last_active_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    
    # Relationships
    conversations = relationship("Conversation", back_populates="user", cascade="all, delete-orphan")

class Conversation(Base):
    __tablename__ = 'conversations'

    conversation_id = Column(Integer, primary_key=True)
    user_id = Column(String(255), ForeignKey('users.telegram_id'), nullable=False, unique=True)
    state = Column(Enum(ConversationState), default=ConversationState.ACTIVE)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    
    # JSONB for onboarding progress
    onboarding_progress = Column(JSONB, default=lambda: {
        "name": None,
        "story": [],  # Multiple entries for background/journey
        "current_situation": [],  # Multiple aspects of current status
        "primary_goal": None,  # Keep single as this should be focused
        "available_resources": [],  # Multiple skills/tools/resources
        "key_challenges": [],  # Multiple challenges they face
        "how_growgami_help": [],  # Multiple ways Growgami can help
        "telegram_handle": None,  # Keep single as it's a specific identifier
        "current_field": "name",
        "is_interrupted": False,
        "last_onboarding_field": None,
        "completion_status": {}
    })
    
    # Relationships
    user = relationship("User", back_populates="conversations")
    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")

class Message(Base):
    __tablename__ = 'messages'

    message_id = Column(Integer, primary_key=True)
    conversation_id = Column(Integer, ForeignKey('conversations.conversation_id'), nullable=False)
    user_id = Column(String(255), ForeignKey('users.telegram_id'), nullable=False)
    sender = Column(String(50), nullable=False)  # 'user' or 'bot'
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    order_index = Column(Integer, nullable=False)
    
    # Relationship with conversation
    conversation = relationship("Conversation", back_populates="messages") 