import enum
from sqlalchemy import (
    create_engine, Column, String, DateTime, Text, JSON, ForeignKey, Enum, UniqueConstraint, text,
    Index # Added import for Index
)
from sqlalchemy.orm import relationship, sessionmaker, declarative_base
from sqlalchemy.sql import func
import datetime

from ..config import DATABASE_URL # Use relative import

Base = declarative_base()

class User(Base):
    __tablename__ = 'users'

    telegram_id = Column(String, primary_key=True)
    name = Column(String)
    username = Column(String, nullable=True) # Telegram username can be optional
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    last_active_at = Column(DateTime(timezone=True), onupdate=func.now(), server_default=func.now())

    # Relationship to ConversationSessions
    sessions = relationship("ConversationSession", back_populates="user")

    def __repr__(self):
        return f"<User(telegram_id='{self.telegram_id}', name='{self.name}', username='{self.username}')>"

class ConversationStatus(enum.Enum):
    ACTIVE = "ACTIVE"
    ARCHIVED = "ARCHIVED"
    COMPLETED = "COMPLETED"

class ConversationSession(Base):
    __tablename__ = 'conversation_sessions'

    id = Column(String, primary_key=True) # Assuming UUID or similar string ID
    user_id = Column(String, ForeignKey('users.telegram_id'), nullable=False)
    conversation_type = Column(String, default="onboarding", nullable=False)
    status = Column(Enum(ConversationStatus), default=ConversationStatus.ACTIVE, nullable=False)
    started_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now(), server_default=func.now())
    session_metadata = Column(JSON, nullable=True) # Using JSONB equivalent in Postgres

    # Relationship back to User
    user = relationship("User", back_populates="sessions")
    # Relationship to Messages
    messages = relationship("Message", back_populates="session", cascade="all, delete-orphan")
    # Relationship to OnboardingFields
    onboarding_fields = relationship("OnboardingField", back_populates="session", cascade="all, delete-orphan")

    # Define a partial unique index instead of constraint for active sessions
    __table_args__ = (
        Index(
            'ix_user_active_session', # Index name
            user_id, status,          # Columns to index
            unique=True,
            postgresql_where=text("status = 'ACTIVE'")
        ),
        # Keep other table args if any, e.g., for OnboardingField
    )

    def __repr__(self):
        return f"<ConversationSession(id='{self.id}', user_id='{self.user_id}', status='{self.status.name}')>"

class SenderType(enum.Enum):
    USER = "user"
    BOT = "bot"

class Message(Base):
    __tablename__ = 'messages'

    id = Column(String, primary_key=True) # Assuming UUID or similar string ID
    session_id = Column(String, ForeignKey('conversation_sessions.id'), nullable=False)
    sender = Column(Enum(SenderType), nullable=False)
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    message_data = Column(JSON, nullable=True) # Using JSONB equivalent in Postgres

    # Relationship back to ConversationSession
    session = relationship("ConversationSession", back_populates="messages")

    def __repr__(self):
        return f"<Message(id='{self.id}', session_id='{self.session_id}', sender='{self.sender.name}', timestamp='{self.timestamp}')>"

class OnboardingField(Base):
    __tablename__ = 'onboarding_fields'

    id = Column(String, primary_key=True) # Assuming UUID or similar string ID
    session_id = Column(String, ForeignKey('conversation_sessions.id'), nullable=False)
    field_name = Column(String, nullable=False)
    field_value = Column(Text, nullable=True) # Value can be string or JSON array representation
    updated_at = Column(DateTime(timezone=True), onupdate=func.now(), server_default=func.now())

    # Relationship back to ConversationSession
    session = relationship("ConversationSession", back_populates="onboarding_fields")

    # Unique constraint per session and field name
    __table_args__ = (
        UniqueConstraint('session_id', 'field_name', name='uq_session_field_name'),
    )

    def __repr__(self):
        return f"<OnboardingField(id='{self.id}', session_id='{self.session_id}', field_name='{self.field_name}')>"

# Example of setting up the engine (can be moved to a separate db setup file)
# engine = create_engine(DATABASE_URL)
# Base.metadata.create_all(engine) # This creates the tables if they don't exist

# SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# def get_db():
#     db = SessionLocal()
#     try:
#         yield db
#     finally:
#         db.close()

# print("SQLAlchemy models defined.") 