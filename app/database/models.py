from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Text, ForeignKey, Enum, create_engine, text, UniqueConstraint, Boolean, JSON, BigInteger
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

# Create engine for the application database
logger.info("🔄 Initializing database engine...")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
logger.info("✅ Database engine initialized")

def get_db():
    """Get database session"""
    logger.debug("📊 Creating new database session")
    db = SessionLocal()
    try:
        yield db
    finally:
        logger.debug("📊 Closing database session")
        db.close()

class User(Base):
    __tablename__ = 'users'

    id = Column(Integer, primary_key=True)
    telegram_id = Column(BigInteger, unique=True, nullable=False)
    username = Column(String(255))
    handle = Column(String(255))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    
    # Relationships
    sessions = relationship("ConversationSession", back_populates="user", cascade="all, delete-orphan")
    onboarding_fields = relationship("OnboardingField", back_populates="user", cascade="all, delete-orphan")
    onboarding_progress = relationship("OnboardingProgress", back_populates="user", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<User(id={self.id}, telegram_id={self.telegram_id}, username='{self.username}')>"

class ConversationSession(Base):
    __tablename__ = "conversation_sessions"
    
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    status = Column(String(50), nullable=False, default="active")
    started_at = Column(DateTime(timezone=True), nullable=False, default=func.now())
    ended_at = Column(DateTime(timezone=True), nullable=True)
    
    # Relationships
    user = relationship("User", back_populates="sessions")
    messages = relationship("Message", back_populates="session", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<ConversationSession(id={self.id}, user_id={self.user_id}, status='{self.status}')>"

class Message(Base):
    __tablename__ = 'messages'
    
    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey('conversation_sessions.id'), nullable=False)
    sender = Column(String(50), nullable=False)  # 'user' or 'bot'
    content = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationship
    session = relationship("ConversationSession", back_populates="messages")

    def __repr__(self):
        return f"<Message(id={self.id}, session_id={self.session_id}, sender='{self.sender}')>"

class OnboardingField(Base):
    __tablename__ = 'onboarding_fields'
    
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey('users.id'), nullable=False)
    field_name = Column(String(255), nullable=False)
    answer = Column(JSONB, nullable=True)  # Can store both single value and multiple answers
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    
    # Relationship
    user = relationship("User", back_populates="onboarding_fields")

    def __repr__(self):
        return f"<OnboardingField(id={self.id}, user_id={self.user_id}, field_name='{self.field_name}')>"

class OnboardingProgress(Base):
    __tablename__ = 'onboarding_progress'
    
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey('users.id'), nullable=False)
    current_field = Column(String(255), nullable=False)
    is_complete = Column(Boolean, default=False)
    field_type = Column(String(50))  # 'string' or 'array'
    progress_index = Column(Integer)  # Order within the onboarding sequence
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    
    # Relationship
    user = relationship("User", back_populates="onboarding_progress")

    def __repr__(self):
        return f"<OnboardingProgress(id={self.id}, user_id={self.user_id}, current_field='{self.current_field}')>" 