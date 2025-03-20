import logging
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import and_, desc
from typing import Optional, List, Dict, Any, Tuple
from sqlalchemy.sql import func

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
            progress = conversation.onboarding_progress or {}
            
            # Update the field value
            progress[field] = value
            
            # Find the next unanswered required field
            sequence = list(ONBOARDING_PROMPTS.keys())
            current_index = sequence.index(field)
            
            # Look for the next unanswered required field
            next_field = None
            for next_field_name in sequence[current_index + 1:]:
                if not progress.get(next_field_name) and not ONBOARDING_PROMPTS[next_field_name].get("optional", False):
                    next_field = next_field_name
                    break
            
            # If no next field found, look from the beginning
            if not next_field:
                for field_name in sequence:
                    if not progress.get(field_name) and not ONBOARDING_PROMPTS[field_name].get("optional", False):
                        next_field = field_name
                        break
            
            # Update current_question to the next field's question
            if next_field:
                progress["current_question"] = ONBOARDING_PROMPTS[next_field]["question"]
            else:
                progress["current_question"] = None
            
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
        current_field = progress.get("current_question")
        
        # If we have a current field, get the next one in sequence
        if current_field:
            for field, prompt_data in ONBOARDING_PROMPTS.items():
                if field == current_field:
                    # Find the next unanswered required field
                    sequence = list(ONBOARDING_PROMPTS.keys())
                    current_index = sequence.index(field)
                    for next_field in sequence[current_index + 1:]:
                        if not progress.get(next_field) and not ONBOARDING_PROMPTS[next_field].get("optional", False):
                            return ONBOARDING_PROMPTS[next_field]["question"]
                    break
        
        # If no current field or we've reached the end, start from the first unanswered required field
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

    def get_conversation_context(self, conversation_id: int, message_limit: int = 10) -> Dict[str, Any]:
        """Get full conversation context including user, progress, and recent messages"""
        conversation = self.session.query(Conversation).filter(
            Conversation.conversation_id == conversation_id
        ).first()
        
        if not conversation:
            return {}
        
        # Get recent messages
        messages = self.get_conversation_history(conversation_id, message_limit)
        
        # Get user info
        user = self.session.query(User).filter(User.telegram_id == conversation.user_id).first()
        
        return {
            "conversation_id": conversation_id,
            "state": conversation.state.value,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
            "onboarding_progress": conversation.onboarding_progress,
            "user": {
                "telegram_id": user.telegram_id,
                "name": user.name,
                "username": user.username
            } if user else None,
            "recent_messages": [
                {
                    "message_id": msg.message_id,
                    "sender": msg.sender,
                    "content": msg.content,
                    "timestamp": msg.timestamp,
                    "order_index": msg.order_index
                }
                for msg in messages
            ]
        }

    def update_conversation_state(self, conversation_id: int, state: ConversationState) -> Conversation:
        """Update the state of a conversation"""
        conversation = self.session.query(Conversation).filter(
            Conversation.conversation_id == conversation_id
        ).first()
        
        if conversation:
            conversation.state = state
            conversation.updated_at = datetime.utcnow()
            self.session.commit()
            logger.info(f"Updated conversation {conversation_id} state to {state.value}")
        
        return conversation

    def get_onboarding_progress(self, conversation_id: int) -> Dict[str, Any]:
        """Get the current onboarding progress with field descriptions"""
        conversation = self.session.query(Conversation).filter(
            Conversation.conversation_id == conversation_id
        ).first()
        
        if not conversation:
            return {}
        
        progress = conversation.onboarding_progress
        return {
            field: {
                "value": progress.get(field),
                "question": prompt_data["question"],
                "optional": prompt_data.get("optional", False)
            }
            for field, prompt_data in ONBOARDING_PROMPTS.items()
        }

    def is_onboarding_complete(self, conversation_id: int) -> bool:
        """Check if all required onboarding fields are filled"""
        progress = self.get_onboarding_progress(conversation_id)
        return all(
            field_data["value"] is not None or field_data["optional"]
            for field_data in progress.values()
        )

    def get_conversation_stats(self, conversation_id: int) -> Dict[str, Any]:
        """Get statistics about the conversation"""
        conversation = self.session.query(Conversation).filter(
            Conversation.conversation_id == conversation_id
        ).first()
        
        if not conversation:
            return {}
        
        # Get message counts by sender
        message_counts = self.session.query(
            Message.sender,
            func.count(Message.message_id)
        ).filter(
            Message.conversation_id == conversation_id
        ).group_by(Message.sender).all()
        
        # Get conversation duration
        duration = conversation.updated_at - conversation.created_at
        
        return {
            "total_messages": sum(count for _, count in message_counts),
            "message_counts": dict(message_counts),
            "duration_minutes": duration.total_seconds() / 60,
            "state": conversation.state.value,
            "onboarding_complete": self.is_onboarding_complete(conversation_id)
        }

    def complete_conversation(self, conversation_id: int) -> Conversation:
        """Mark a conversation as complete and archive it"""
        conversation = self.session.query(Conversation).filter(
            Conversation.conversation_id == conversation_id
        ).first()
        
        if conversation and self.is_onboarding_complete(conversation_id):
            conversation.state = ConversationState.COMPLETED
            conversation.updated_at = datetime.utcnow()
            self.session.commit()
            logger.info(f"Marked conversation {conversation_id} as completed")
        else:
            logger.warning(f"Could not complete conversation {conversation_id} - incomplete onboarding")
        
        return conversation 