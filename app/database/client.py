import logging
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import and_, desc
from typing import Optional, List, Dict, Any, Tuple
from sqlalchemy.sql import func
from sqlalchemy.exc import IntegrityError

from .models import User, Conversation, Message, ConversationState
from ..prompts.onboarding import (
    ONBOARDING_FIELDS,
    ONBOARDING_SEQUENCE,
    get_field,
    get_next_field,
    get_required_fields,
    get_array_fields,
    get_single_fields
)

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
        elif name:  # Update name if provided
            user.name = name
            self.session.commit()
            logger.info(f"Updated name for user {telegram_id}: {name}")
        
        return user

    def get_or_create_conversation(self, user_id: str) -> Conversation:
        """Get or create single conversation for user.
        Each user should have exactly one conversation that gets reused."""
        try:
            # Try to get existing conversation
            conversation = self.session.query(Conversation).filter(
                Conversation.user_id == user_id
            ).first()
            
            if conversation:
                # Always ensure conversation is active
                if conversation.state != ConversationState.ACTIVE:
                    conversation.state = ConversationState.ACTIVE
                    conversation.updated_at = func.now()
                    logger.info(f"Reactivating conversation for user {user_id}")
                self.session.commit()
                return conversation
            
            # Create first and only conversation for this user
            conversation = Conversation(user_id=user_id)
            self.session.add(conversation)
            self.session.commit()
            logger.info(f"Created first conversation for user {user_id}")
            return conversation
            
        except IntegrityError:
            # In case of race condition where conversation was created between our check and insert
            self.session.rollback()
            conversation = self.session.query(Conversation).filter(
                Conversation.user_id == user_id
            ).first()
            logger.info(f"Using existing conversation for user {user_id} after integrity error")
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

    def get_conversation_history(self, conversation_id: int, limit: int = None) -> List[Message]:
        """Get all messages from conversation in order"""
        query = self.session.query(Message).filter(
            Message.conversation_id == conversation_id
        ).order_by(Message.order_index.desc())
        
        if limit:
            query = query.limit(limit)
            
        return query.all()

    def update_onboarding_progress(self, conversation_id: int, field: str, value: Any) -> Optional[Conversation]:
        """Update a specific field in the onboarding progress"""
        try:
            conversation = self.session.query(Conversation).filter(
                Conversation.conversation_id == conversation_id
            ).first()
            
            if not conversation:
                logger.error(f"No conversation found with ID {conversation_id}")
                return None
            
            # Get existing progress or initialize with default values
            progress = dict(conversation.onboarding_progress or {})
            
            # Handle special fields that aren't in ONBOARDING_FIELDS
            special_fields = {"current_field", "is_interrupted", "last_onboarding_field"}
            if field in special_fields:
                progress[field] = value
                conversation.onboarding_progress = progress
                self.session.commit()
                logger.info(f"Updated special field {field} to {value} for conversation {conversation_id}")
                return conversation
            
            # Get field configuration for regular onboarding fields
            field_config = get_field(field)
            if not field_config:
                logger.error(f"Invalid field: {field}")
                return None
            
            # Ensure all fields exist with proper types
            for field_name in get_array_fields():
                if field_name not in progress or progress[field_name] is None:
                    progress[field_name] = []
                elif isinstance(progress[field_name], str):  # Handle migration from old format
                    progress[field_name] = [progress[field_name]]
                elif not isinstance(progress[field_name], list):
                    progress[field_name] = []
            
            for field_name in get_single_fields():
                if field_name not in progress:
                    progress[field_name] = None
            
            # Clean and validate the new value
            if field_config["is_array"]:
                # Handle both string and list inputs
                values_to_add = [value] if isinstance(value, str) else value
                
                for val in values_to_add:
                    cleaned_value = val.strip() if val else val
                    if cleaned_value:
                        # Check for semantic duplicates (case insensitive and similar text)
                        value_lower = cleaned_value.lower()
                        is_duplicate = any(
                            existing.lower() == value_lower or
                            value_lower in existing.lower() or
                            existing.lower() in value_lower
                            for existing in progress[field]
                        )
                        
                        if not is_duplicate:
                            progress[field].append(cleaned_value)
                            logger.info(f"Added new value to {field} array for conversation {conversation_id}: {cleaned_value}")
                        else:
                            logger.info(f"Skipped duplicate value for {field}: {cleaned_value}")
            else:
                # Single value fields
                progress[field] = value.strip() if value else value
                logger.info(f"Setting {field}={value} for conversation {conversation_id}")
            
            # Update completion status for regular fields
            if "completion_status" not in progress:
                progress["completion_status"] = {}
            
            progress["completion_status"][field] = bool(progress.get(field)) if not field_config["is_array"] else bool(progress.get(field) and len(progress[field]) > 0)
            
            # Add required metadata fields if they don't exist
            if "is_interrupted" not in progress:
                progress["is_interrupted"] = False
            if "last_onboarding_field" not in progress:
                progress["last_onboarding_field"] = None
            if "current_field" not in progress:
                progress["current_field"] = "name"
            
            # Explicitly update the conversation's onboarding_progress
            conversation.onboarding_progress = progress
            self.session.flush()  # Ensure the changes are pushed to the session
            self.session.commit()
            
            # Verify the update
            self.session.refresh(conversation)
            logger.info(f"Successfully updated onboarding progress for conversation {conversation_id}. New progress: {conversation.onboarding_progress}")
            return conversation
            
        except Exception as e:
            logger.error(f"Error updating onboarding progress: {str(e)}")
            self.session.rollback()
            return None

    def get_next_onboarding_prompt(self, conversation_id: int) -> Optional[str]:
        """Get the next unanswered onboarding prompt"""
        try:
            conversation = self.session.query(Conversation).filter(
                Conversation.conversation_id == conversation_id
            ).first()
            
            if not conversation:
                logger.info("No conversation found, returning first prompt")
                return get_field(ONBOARDING_SEQUENCE[0])["question"]
            
            progress = conversation.onboarding_progress
            current_field = progress.get("current_field")
            
            # If we have a current field, return its question
            if current_field:
                field_config = get_field(current_field)
                if field_config:
                    return field_config["question"]
            
            # If no current field, find the first unanswered required field
            for field_name in ONBOARDING_SEQUENCE:
                field_config = get_field(field_name)
                if not field_config["optional"]:
                    if field_config["is_array"]:
                        if not progress.get(field_name) or len(progress[field_name]) == 0:
                            logger.info(f"Found next unanswered field: {field_name}")
                            return field_config["question"]
                    else:
                        if not progress.get(field_name):
                            logger.info(f"Found next unanswered field: {field_name}")
                            return field_config["question"]
            
            logger.info("No more unanswered required fields found")
            return None
            
        except Exception as e:
            logger.error(f"Error getting next onboarding prompt: {str(e)}")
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

    def get_conversation_context(self, conversation_id: int, message_limit: int = None) -> Dict[str, Any]:
        """Get full conversation context including user, progress, and all messages"""
        conversation = self.session.query(Conversation).filter(
            Conversation.conversation_id == conversation_id
        ).first()
        
        if not conversation:
            return {}
        
        # Get all messages from current conversation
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
                "question": get_field(field)["question"],
                "optional": get_field(field)["optional"]
            }
            for field in ONBOARDING_FIELDS.keys()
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
        """Mark onboarding as complete but keep conversation active"""
        conversation = self.session.query(Conversation).filter(
            Conversation.conversation_id == conversation_id
        ).first()
        
        if conversation and self.is_onboarding_complete(conversation_id):
            # Update onboarding progress to reflect completion
            progress = dict(conversation.onboarding_progress)
            progress["completion_status"] = {
                field: True for field in progress.keys() 
                if field not in ["current_field", "is_interrupted", "last_onboarding_field", "completion_status"]
            }
            conversation.onboarding_progress = progress
            conversation.updated_at = func.now()
            self.session.commit()
            logger.info(f"Marked onboarding as complete for conversation {conversation_id}")
        else:
            logger.warning(f"Could not mark conversation {conversation_id} as complete - incomplete onboarding")
        
        return conversation

    def update_interruption_state(self, conversation_id: int, is_interrupted: bool, 
                                last_onboarding_field: str = None, current_field: str = None) -> Optional[Conversation]:
        """Update the interruption state of a conversation"""
        try:
            conversation = self.session.query(Conversation).filter(
                Conversation.conversation_id == conversation_id
            ).first()
            
            if conversation:
                progress = conversation.onboarding_progress
                progress["is_interrupted"] = is_interrupted
                
                if last_onboarding_field is not None:
                    progress["last_onboarding_field"] = last_onboarding_field
                
                if current_field is not None:
                    progress["current_field"] = current_field
                    
                conversation.onboarding_progress = progress
                self.session.commit()
                logger.info(f"Updated interruption state for conversation {conversation_id}: interrupted={is_interrupted}")
                return conversation
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to update interruption state: {str(e)}")
            self.session.rollback()
            return None

    def cleanup_duplicate_conversations(self):
        """Clean up duplicate conversations, ensuring only one conversation per user exists."""
        try:
            # Get all users with conversations
            users = self.session.query(Conversation.user_id).distinct().all()
            
            for (user_id,) in users:
                # Get all conversations for this user
                conversations = self.session.query(Conversation).filter(
                    Conversation.user_id == user_id
                ).order_by(Conversation.updated_at.desc()).all()
                
                if len(conversations) > 1:
                    # Keep the most recent conversation
                    most_recent = conversations[0]
                    
                    # Delete all other conversations
                    for conv in conversations[1:]:
                        logger.info(f"Removing duplicate conversation {conv.conversation_id} for user {user_id}")
                        self.session.delete(conv)
                    
                    # Ensure the kept conversation is active
                    most_recent.state = ConversationState.ACTIVE
                    most_recent.updated_at = func.now()
            
            self.session.commit()
            logger.info("Completed cleanup of duplicate conversations")
            
        except Exception as e:
            logger.error(f"Error cleaning up duplicate conversations: {str(e)}")
            self.session.rollback() 