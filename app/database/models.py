from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Text, ForeignKey, Enum, create_engine, text, UniqueConstraint, Numeric
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
from sqlalchemy.sql import func
from sqlalchemy.exc import SQLAlchemyError
import enum
import json
import logging
import os
from dotenv import load_dotenv

from .config import DATABASE_URL

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

# Create SQLAlchemy base class
Base = declarative_base()

def create_database():
    """Create the database if it doesn't exist"""
    try:
        # Extract database name from DATABASE_URL
        db_name = DATABASE_URL.split('/')[-1]
        # Create connection URL for postgres database using environment variables
        postgres_url = f"postgresql://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}@{os.getenv('POSTGRES_HOST')}:{os.getenv('POSTGRES_PORT')}/postgres"
        # Create connection to default postgres database with autocommit
        engine = create_engine(postgres_url, isolation_level='AUTOCOMMIT')
        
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

class ConversationStatus(enum.Enum):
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
    sessions = relationship("ConversationSession", back_populates="user", cascade="all, delete-orphan")

class ConversationSession(Base):
    """Represents a conversation session with a user"""
    __tablename__ = "conversation_sessions"
    
    id = Column(Integer, primary_key=True)
    user_id = Column(String(255), ForeignKey("users.telegram_id"), nullable=False)
    conversation_type = Column(String(50), nullable=False, default="onboarding")
    status = Column(Enum(ConversationStatus), nullable=False, default=ConversationStatus.ACTIVE)
    started_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)
    session_metadata = Column(JSONB, nullable=True)  # Renamed from metadata to session_metadata
    
    # Relationships
    user = relationship("User", back_populates="sessions")
    messages = relationship("Message", back_populates="session", cascade="all, delete-orphan")
    onboarding_fields = relationship("OnboardingField", back_populates="session", cascade="all, delete-orphan")
    
    # Unique constraint to ensure only one active conversation per user
    __table_args__ = (
        UniqueConstraint('user_id', 'status', name='uix_user_active_session'),
    )

class Message(Base):
    __tablename__ = 'messages'
    
    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey('conversation_sessions.id'), nullable=False)
    sender = Column(String(20), nullable=False)  # 'user', 'bot', etc.
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    intent = Column(String(50))  # For intent classification
    message_metadata = Column(JSONB, default=dict)  # For rich context data
    
    # Relationship
    session = relationship("ConversationSession", back_populates="messages")

class OnboardingField(Base):
    __tablename__ = 'onboarding_fields'
    
    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey('conversation_sessions.id'), nullable=False)
    field_name = Column(String(100), nullable=False)
    field_value = Column(Text)  # Can store either string or JSON array
    source = Column(String(50))  # 'user', 'system', 'grok'
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    confidence_score = Column(Numeric(3, 2))  # For answer quality
    
    # Remove unique constraint to allow multiple values for array fields
    # __table_args__ = (
    #     UniqueConstraint('session_id', 'field_name', name='uix_field_name'),
    # )
    
    # Relationship
    session = relationship("ConversationSession", back_populates="onboarding_fields")
    
    def __repr__(self):
        return f"<OnboardingField(session_id={self.session_id}, field_name='{self.field_name}', value='{self.field_value}')>" 