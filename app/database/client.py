import logging
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import and_, desc, func
from typing import Optional, List, Dict, Any, Tuple, Union
from sqlalchemy.exc import IntegrityError

from .models import User, ConversationSession, Message, OnboardingField, ConversationStatus
from ..prompts.onboarding import (
    ONBOARDING_FIELDS,
    ONBOARDING_SEQUENCE,
    get_field,
    get_next_field,
    get_required_fields,
    get_array_fields,
    get_single_fields
)
from ..knowledge.knowledge_base import KnowledgeBase

logger = logging.getLogger(__name__)

class DatabaseClient:
    def __init__(self, session: Session):
        self.session = session
        self.knowledge_base = KnowledgeBase()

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

    def get_or_create_session(self, user_id: str, conversation_type: str = "onboarding") -> ConversationSession:
        """Get or create a new conversation session for user"""
        try:
            # Try to get existing active session
            session = self.session.query(ConversationSession).filter(
                ConversationSession.user_id == user_id,
                ConversationSession.status == ConversationStatus.ACTIVE
            ).first()
            
            if session:
                return session
            
            # Archive any existing active session
            existing_active = self.session.query(ConversationSession).filter(
                ConversationSession.user_id == user_id,
                ConversationSession.status == ConversationStatus.ACTIVE
            ).first()
            
            if existing_active:
                existing_active.status = ConversationStatus.ARCHIVED
                existing_active.updated_at = func.now()
            
            # Create new active session
            session = ConversationSession(
                user_id=user_id,
                conversation_type=conversation_type,
                status=ConversationStatus.ACTIVE,
                metadata={
                    "current_field": None,
                    "completed_fields": [],
                    "required_fields": get_required_fields(),
                    "optional_fields": [f for f in ONBOARDING_FIELDS if f not in get_required_fields()],
                    "field_history": {}
                }
            )
            self.session.add(session)
            self.session.commit()
            logger.info(f"Created new session for user {user_id}")
            return session
            
        except IntegrityError:
            self.session.rollback()
            # Try to get the session again after rollback
            session = self.session.query(ConversationSession).filter(
                ConversationSession.user_id == user_id,
                ConversationSession.status == ConversationStatus.ACTIVE
            ).first()
            if session:
                logger.info(f"Using existing session for user {user_id} after integrity error")
                return session
            else:
                logger.error(f"Failed to create or retrieve session for user {user_id}")
                raise

    def add_message(self, session_id: int, sender: str, content: str, intent: Optional[str] = None, metadata: Optional[Dict] = None) -> Message:
        """Add a new message to the session"""
        message = Message(
            session_id=session_id,
            sender=sender,
            content=content,
            intent=intent,
            message_metadata=metadata if isinstance(metadata, dict) else {}
        )
        self.session.add(message)
        self.session.commit()
        return message

    def get_session_history(self, session_id: int, limit: int = None) -> List[Message]:
        """Get all messages from session in order"""
        query = self.session.query(Message).filter(
            Message.session_id == session_id
        ).order_by(Message.timestamp.desc())
        
        if limit:
            query = query.limit(limit)
            
        messages = query.all()
        
        # Ensure metadata is properly initialized for each message
        for msg in messages:
            if not isinstance(msg.message_metadata, dict):
                msg.message_metadata = {}
                
        return messages

    def update_onboarding_field(self, session_id: int, field_name: str, field_value: Union[str, List[str]], 
                              source: str = "user", confidence_score: float = 1.0) -> Optional[OnboardingField]:
        """Update or create an onboarding field"""
        try:
            # Get field configuration
            field_config = get_field(field_name)
            if not field_config:
                logger.error(f"Invalid field name: {field_name}")
                return None
            
            # Handle array fields
            if field_config["is_array"]:
                if isinstance(field_value, str):
                    field_value = [field_value]
                elif not isinstance(field_value, list):
                    logger.error(f"Invalid value type for array field {field_name}")
                    return None
                    
                # Get existing values for this field
                existing_fields = self.session.query(OnboardingField).filter(
                    OnboardingField.session_id == session_id,
                    OnboardingField.field_name == field_name
                ).all()
                existing_values = {field.field_value for field in existing_fields}
                
                # Store only new values
                fields = []
                for value in field_value:
                    # Skip if value already exists
                    if value in existing_values:
                        logger.info(f"Skipping duplicate value for field {field_name}: {value}")
                        continue
                        
                    field = OnboardingField(
                        session_id=session_id,
                        field_name=field_name,
                        field_value=value,
                        source=source,
                        confidence_score=confidence_score
                    )
                    self.session.add(field)
                    fields.append(field)
                
                if fields:
                    self.session.commit()
                    return fields[0]
                return None
                
            # Handle single value fields
            else:
                if not isinstance(field_value, str):
                    logger.error(f"Invalid value type for single field {field_name}")
                    return None
                    
                # Check for existing field value
                existing_field = self.session.query(OnboardingField).filter(
                    OnboardingField.session_id == session_id,
                    OnboardingField.field_name == field_name
                ).first()
                
                if existing_field:
                    # Skip if value is the same
                    if existing_field.field_value == field_value:
                        logger.info(f"Skipping duplicate value for field {field_name}: {field_value}")
                        return existing_field
                        
                    # Update existing field
                    existing_field.field_value = field_value
                    existing_field.source = source
                    existing_field.confidence_score = confidence_score
                    existing_field.updated_at = datetime.utcnow()
                else:
                    # Create new field
                    existing_field = OnboardingField(
                        session_id=session_id,
                        field_name=field_name,
                        field_value=field_value,
                        source=source,
                        confidence_score=confidence_score
                    )
                    self.session.add(existing_field)
                
                self.session.commit()
                return existing_field
                
        except IntegrityError as e:
            self.session.rollback()
            logger.error(f"Database integrity error: {str(e)}")
            return None
        except Exception as e:
            self.session.rollback()
            logger.error(f"Error updating onboarding field: {str(e)}")
            return None

    def get_session_context(self, session_id: int, message_limit: int = None) -> Dict[str, Any]:
        """Get full session context including user, fields, and messages"""
        try:
            session = self.session.query(ConversationSession).filter(
                ConversationSession.id == session_id
            ).first()
            
            if not session:
                logger.error(f"Session {session_id} not found")
                return {}
                
            user = self.session.query(User).filter(
                User.telegram_id == session.user_id
            ).first()
            
            # Get messages
            messages = self.get_session_history(session_id, message_limit)
            
            # Get field data with array handling
            fields = self.session.query(OnboardingField).filter(
                OnboardingField.session_id == session_id
            ).all()
            
            field_dict = {}
            for field in fields:
                field_config = get_field(field.field_name)
                if field_config and field_config["is_array"]:
                    if field.field_name not in field_dict:
                        field_dict[field.field_name] = []
                    field_dict[field.field_name].append(field.field_value)
                else:
                    field_dict[field.field_name] = field.field_value
            
            return {
                "session_id": session_id,
                "status": session.status.value,
                "started_at": session.started_at,
                "updated_at": session.updated_at,
                "metadata": session.metadata,
                "user": {
                    "telegram_id": user.telegram_id,
                    "name": user.name,
                    "username": user.username
                } if user else None,
                "onboarding_fields": field_dict,
                "recent_messages": [
                    {
                        "id": msg.id,
                        "sender": msg.sender,
                        "content": msg.content,
                        "timestamp": msg.timestamp,
                        "intent": msg.intent,
                        "metadata": msg.message_metadata if isinstance(msg.message_metadata, dict) else {}
                    }
                    for msg in messages
                ]
            }
        except Exception as e:
            logger.error(f"Error getting session context: {str(e)}")
            return {}

    def get_next_onboarding_prompt(self, session_id: int) -> Optional[str]:
        """Get the next unanswered onboarding prompt"""
        try:
            session = self.session.query(ConversationSession).filter(
                ConversationSession.id == session_id
            ).first()
            
            if not session:
                logger.info("No session found, returning first prompt")
                return get_field(ONBOARDING_SEQUENCE[0])["question"]
            
            # Get current field from metadata
            current_field = session.metadata.get("current_field")
            
            # If we have a current field, return its question
            if current_field:
                field_config = get_field(current_field)
                if field_config:
                    return field_config["question"]
            
            # Get all fields for this session
            fields = self.session.query(OnboardingField).filter(
                OnboardingField.session_id == session_id
            ).all()
            answered_fields = {field.field_name for field in fields}
            
            # Find first unanswered required field
            for field_name in ONBOARDING_SEQUENCE:
                field_config = get_field(field_name)
                if not field_config["optional"] and field_name not in answered_fields:
                            logger.info(f"Found next unanswered field: {field_name}")
                            return field_config["question"]
            
            logger.info("No more unanswered required fields found")
            return None
            
        except Exception as e:
            logger.error(f"Error getting next onboarding prompt: {str(e)}")
            return None

    def archive_old_sessions(self, minutes: int = 180):
        """Archive sessions that have been inactive for the specified duration"""
        cutoff_time = datetime.utcnow() - timedelta(minutes=minutes)
        
        old_sessions = self.session.query(ConversationSession).filter(
            and_(
                ConversationSession.status == ConversationStatus.ACTIVE,
                ConversationSession.updated_at < cutoff_time
            )
        ).all()
        
        for session in old_sessions:
            session.status = ConversationStatus.ARCHIVED
        
        self.session.commit()
        logger.info(f"Archived {len(old_sessions)} old sessions")

    def get_user_active_session(self, user_id: str) -> Optional[ConversationSession]:
        """Get the active session for a user"""
        return self.session.query(ConversationSession).filter(
            and_(
                ConversationSession.user_id == user_id,
                ConversationSession.status == ConversationStatus.ACTIVE
            )
        ).first()

    def update_user_last_active(self, user_id: str):
        """Update the last_active_at timestamp for a user"""
        user = self.session.query(User).filter(User.telegram_id == user_id).first()
        if user:
            user.last_active_at = datetime.utcnow()
            self.session.commit()

    def update_session_status(self, session_id: int, status: ConversationStatus) -> ConversationSession:
        """Update the status of a session"""
        session = self.session.query(ConversationSession).filter(
            ConversationSession.id == session_id
        ).first()
        
        if session:
            session.status = status
            session.updated_at = datetime.utcnow()
            self.session.commit()
            logger.info(f"Updated session {session_id} status to {status.value}")
        
        return session

    def is_onboarding_complete(self, session_id: int) -> bool:
        """Check if all required onboarding fields are filled"""
        fields = self.session.query(OnboardingField).filter(
            OnboardingField.session_id == session_id
        ).all()
        
        answered_fields = {field.field_name for field in fields}
        
        return all(
            field_name in answered_fields or get_field(field_name)["optional"]
            for field_name in ONBOARDING_FIELDS.keys()
        )

    def get_session_stats(self, session_id: int) -> Dict[str, Any]:
        """Get statistics about the session"""
        session = self.session.query(ConversationSession).filter(
            ConversationSession.id == session_id
        ).first()
        
        if not session:
            return {}
        
        # Get message counts by sender
        message_counts = self.session.query(
            Message.sender,
            func.count(Message.id)
        ).filter(
            Message.session_id == session_id
        ).group_by(Message.sender).all()
        
        # Get conversation duration
        duration = session.updated_at - session.started_at
        
        return {
            "total_messages": sum(count for _, count in message_counts),
            "message_counts": dict(message_counts),
            "duration_minutes": duration.total_seconds() / 60,
            "status": session.status.value,
            "onboarding_complete": self.is_onboarding_complete(session_id)
        }

    def complete_session(self, session_id: int) -> ConversationSession:
        """Mark session as completed"""
        session = self.session.query(ConversationSession).filter(
            ConversationSession.id == session_id
        ).first()
        
        if session and self.is_onboarding_complete(session_id):
            session.status = ConversationStatus.COMPLETED
            session.updated_at = datetime.utcnow()
            self.session.commit()
            logger.info(f"Marked session {session_id} as completed")
        else:
            logger.warning(f"Could not mark session {session_id} as complete - incomplete onboarding")
        
        return session

    def update_session_metadata(self, session_id: int, metadata: Dict[str, Any]) -> ConversationSession:
        """Update session metadata"""
        session = self.session.query(ConversationSession).filter(
            ConversationSession.id == session_id
            ).first()
            
        if session:
            session.metadata.update(metadata)
            session.updated_at = datetime.utcnow()
            self.session.commit()
            logger.info(f"Updated metadata for session {session_id}")
        
        return session

    def get_session(self, session_id: str) -> ConversationSession:
        """Get a conversation session by ID"""
        return self.session.query(ConversationSession).filter(ConversationSession.id == session_id).first()

    def get_session_fields(self, session_id: str) -> List[OnboardingField]:
        """Get onboarding fields for a session"""
        return self.session.query(OnboardingField).filter(OnboardingField.session_id == session_id).all()

    def get_session_grok_responses(self, session_id: int) -> List[Dict[str, Any]]:
        """Get Grok responses for a session.
        
        Args:
            session_id: The ID of the conversation session
            
        Returns:
            List of Grok responses with their metadata
        """
        try:
            # For now, just return an empty list since we're not storing responses
            return []
            
        except Exception as e:
            logger.error(f"Error retrieving Grok responses: {str(e)}")
            return [] 