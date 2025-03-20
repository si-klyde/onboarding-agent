import logging
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import and_, desc
from typing import Optional, List, Dict, Any

from .models import User, Conversation, Message, ConversationState
from ..prompts.onboarding import ONBOARDING_PROMPTS

logger = logging.getLogger(__name__)

class DatabaseClient:
    def __init__(self, session: Session):
        self.session = session

    def get_or_create_user(self, telegram_id: str, username: Optional[str] = None, name: Optional[str] = None) -> User:
        """Get existing user or create new one"""
        user = self.session.query(User).filter(User.telegram_id == telegram_id).first()
        
        if not user:
            user = User(
                telegram_id=telegram_id,
                username=username,
                name=name
            )
            self.session.add(user)
            self.session.commit()
            logger.info(f"Created new user: {telegram_id}")
        
        return user

    def get_or_create_conversation(self, user_id: str) -> Conversation:
        """Get active conversation or create new one for user"""
        conversation = self.session.query(Conversation).filter(
            and_(
                Conversation.user_id == user_id,
                Conversation.state == ConversationState.ACTIVE
            )
        ).first()
        
        if not conversation:
            conversation = Conversation(user_id=user_id)
            self.session.add(conversation)
            self.session.commit()
            logger.info(f"Created new conversation for user {user_id}")
        
        return conversation

    def add_message(self, conversation_id: int, user_id: str, sender: str, content: str) -> Message:
        """Add a new message to the conversation"""
        # Get the next order_index
        last_message = self.session.query(Message).filter(
            Message.conversation_id == conversation_id
        ).order_by(desc(Message.order_index)).first()
        
        order_index = 1 if not last_message else last_message.order_index + 1
        
        message = Message(
            conversation_id=conversation_id,
            user_id=user_id,
            sender=sender,
            content=content,
            order_index=order_index
        )
        self.session.add(message)
        self.session.commit()
        return message

    def get_conversation_history(self, conversation_id: int, limit: int = 10) -> List[Message]:
        """Get recent messages from conversation in order"""
        return self.session.query(Message).filter(
            Message.conversation_id == conversation_id
        ).order_by(Message.order_index.desc()).limit(limit).all()

    def update_onboarding_progress(self, conversation_id: int, field: str, value: str) -> Conversation:
        """Update a specific field in onboarding progress"""
        conversation = self.session.query(Conversation).filter(
            Conversation.conversation_id == conversation_id
        ).first()
        
        if conversation:
            progress = conversation.onboarding_progress
            progress[field] = value
            conversation.onboarding_progress = progress
            self.session.commit()
            logger.info(f"Updated {field} for conversation {conversation_id}")
        
        return conversation

    def get_next_onboarding_prompt(self, conversation_id: int) -> Optional[str]:
        """Get the next unanswered onboarding prompt"""
        conversation = self.session.query(Conversation).filter(
            Conversation.conversation_id == conversation_id
        ).first()
        
        if not conversation:
            return ONBOARDING_PROMPTS["name"]["question"]
        
        progress = conversation.onboarding_progress
        for field, prompt_data in ONBOARDING_PROMPTS.items():
            if not progress.get(field) and not prompt_data.get("optional", False):
                return prompt_data["question"]
        
        return None

    def archive_old_conversations(self, minutes: int = 180):
        """Archive conversations that have been inactive for the specified duration"""
        cutoff_time = datetime.utcnow() - timedelta(minutes=minutes)
        
        old_conversations = self.session.query(Conversation).filter(
            and_(
                Conversation.state == ConversationState.ACTIVE,
                Conversation.updated_at < cutoff_time
            )
        ).all()
        
        for conv in old_conversations:
            conv.state = ConversationState.ARCHIVED
        
        self.session.commit()
        logger.info(f"Archived {len(old_conversations)} old conversations")

    def get_user_active_conversation(self, user_id: str) -> Optional[Conversation]:
        """Get the active conversation for a user"""
        return self.session.query(Conversation).filter(
            and_(
                Conversation.user_id == user_id,
                Conversation.state == ConversationState.ACTIVE
            )
        ).first()

    def update_user_last_active(self, user_id: str):
        """Update the last_active_at timestamp for a user"""
        user = self.session.query(User).filter(User.telegram_id == user_id).first()
        if user:
            user.last_active_at = datetime.utcnow()
            self.session.commit() 