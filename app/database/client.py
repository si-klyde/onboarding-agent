import logging
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import and_, desc, func
from typing import Optional, List, Dict, Any, Tuple, Union
from sqlalchemy.exc import IntegrityError

from .models import User, ConversationSession, Message, OnboardingField, OnboardingProgress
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
        logger.debug("🔄 Initializing DatabaseClient")
        self.session = session
        self.knowledge_base = KnowledgeBase()
        logger.debug("✅ DatabaseClient initialized")

    def get_or_create_user(self, telegram_id: int, username: Optional[str] = None, handle: Optional[str] = None) -> User:
        """Get existing user or create new one"""
        logger.debug(f"🔍 Looking up user with telegram_id: {telegram_id}")
        user = self.session.query(User).filter(User.telegram_id == telegram_id).first()
        
        if not user:
            logger.info(f"👤 Creating new user: {telegram_id}")
            user = User(
                telegram_id=telegram_id,
                username=username,
                handle=handle
            )
            self.session.add(user)
            self.session.commit()
            logger.info(f"✅ Created new user: {telegram_id}")
        elif handle:  # Update handle if provided
            logger.info(f"🔄 Updating handle for user {telegram_id}: {handle}")
            user.handle = handle
            self.session.commit()
            logger.info(f"✅ Updated handle for user {telegram_id}")
        
        return user

    def get_or_create_session(self, user_id: int) -> ConversationSession:
        """Get or create a new conversation session for user"""
        try:
            logger.debug(f"🔍 Looking up active session for user: {user_id}")
            # Try to get existing active session
            session = self.session.query(ConversationSession).filter(
                ConversationSession.user_id == user_id,
                ConversationSession.status == "active"
            ).first()
            
            if session:
                logger.info(f"✅ Found existing active session for user {user_id}")
                return session
            
            # Archive any existing active session
            existing_active = self.session.query(ConversationSession).filter(
                ConversationSession.user_id == user_id,
                ConversationSession.status == "active"
            ).first()
            
            if existing_active:
                logger.info(f"📥 Archiving existing active session for user {user_id}")
                existing_active.status = "archived"
                existing_active.ended_at = datetime.utcnow()
            
            # Create new active session
            logger.info(f"🔄 Creating new active session for user {user_id}")
            session = ConversationSession(
                user_id=user_id,
                status="active"
            )
            self.session.add(session)
            self.session.commit()
            logger.info(f"✅ Created new session for user {user_id}")
            return session
            
        except IntegrityError:
            logger.error(f"❌ Integrity error creating session for user {user_id}")
            self.session.rollback()
            # Try to get the session again after rollback
            session = self.session.query(ConversationSession).filter(
                ConversationSession.user_id == user_id,
                ConversationSession.status == "active"
            ).first()
            if session:
                logger.info(f"✅ Retrieved existing session for user {user_id} after rollback")
                return session
            else:
                logger.error(f"❌ Failed to create or retrieve session for user {user_id}")
                raise

    def add_message(self, session_id: int, sender: str, content: str) -> Message:
        """Add a new message to the session"""
        logger.debug(f"📝 Adding new message to session {session_id} from {sender}")
        message = Message(
            session_id=session_id,
            sender=sender,
            content=content
        )
        self.session.add(message)
        self.session.commit()
        logger.info(f"✅ Added message to session {session_id}")
        return message

    def get_session_history(self, session_id: int, limit: int = None) -> List[Message]:
        """Get all messages from session in order"""
        logger.debug(f"📚 Retrieving message history for session {session_id}")
        query = self.session.query(Message).filter(
            Message.session_id == session_id
        ).order_by(Message.created_at.desc())
        
        if limit:
            query = query.limit(limit)
            
        messages = query.all()
        logger.info(f"✅ Retrieved {len(messages)} messages for session {session_id}")
        return messages

    def update_onboarding_field(self, user_id: int, field_name: str, answer: Union[str, List[str]]) -> Optional[OnboardingField]:
        """Update or create an onboarding field"""
        try:
            logger.debug(f"🔄 Updating onboarding field '{field_name}' for user {user_id}")
            # Get field configuration
            field_config = get_field(field_name)
            if not field_config:
                logger.error(f"❌ Invalid field name: {field_name}")
                return None
            
            # Handle array fields
            if field_config["is_array"]:
                if isinstance(answer, str):
                    answer = [answer]
                elif not isinstance(answer, list):
                    logger.error(f"❌ Invalid value type for array field {field_name}")
                    return None
                    
                # Get existing field
                existing_field = self.session.query(OnboardingField).filter(
                    OnboardingField.user_id == user_id,
                    OnboardingField.field_name == field_name
                ).first()
                
                if existing_field:
                    # Update existing field
                    logger.info(f"🔄 Updating existing array field '{field_name}' for user {user_id}")
                    existing_field.answer = answer
                    existing_field.updated_at = datetime.utcnow()
                else:
                    # Create new field
                    logger.info(f"🔄 Creating new array field '{field_name}' for user {user_id}")
                    existing_field = OnboardingField(
                        user_id=user_id,
                        field_name=field_name,
                        answer=answer
                    )
                    self.session.add(existing_field)
                
                self.session.commit()
                logger.info(f"✅ Updated array field '{field_name}' for user {user_id}")
                return existing_field
                
            # Handle single value fields
            else:
                if not isinstance(answer, str):
                    logger.error(f"❌ Invalid value type for single field {field_name}")
                    return None
                    
                # Check for existing field
                existing_field = self.session.query(OnboardingField).filter(
                    OnboardingField.user_id == user_id,
                    OnboardingField.field_name == field_name
                ).first()
                
                if existing_field:
                    # Skip if value is the same
                    if existing_field.answer == answer:
                        logger.info(f"⏭️ Skipping duplicate value for field '{field_name}': {answer}")
                        return existing_field
                        
                    # Update existing field
                    logger.info(f"🔄 Updating existing field '{field_name}' for user {user_id}")
                    existing_field.answer = answer
                    existing_field.updated_at = datetime.utcnow()
                else:
                    # Create new field
                    logger.info(f"🔄 Creating new field '{field_name}' for user {user_id}")
                    existing_field = OnboardingField(
                        user_id=user_id,
                        field_name=field_name,
                        answer=answer
                    )
                    self.session.add(existing_field)
                
                self.session.commit()
                logger.info(f"✅ Updated field '{field_name}' for user {user_id}")
                return existing_field
                
        except IntegrityError as e:
            logger.error(f"❌ Database integrity error: {str(e)}")
            self.session.rollback()
            return None
        except Exception as e:
            logger.error(f"❌ Error updating onboarding field: {str(e)}")
            self.session.rollback()
            return None

    def update_onboarding_progress(self, user_id: int, current_field: str, field_type: str, progress_index: int) -> OnboardingProgress:
        """Update or create onboarding progress for a user"""
        try:
            logger.debug(f"🔄 Updating onboarding progress for user {user_id}")
            progress = self.session.query(OnboardingProgress).filter(
                OnboardingProgress.user_id == user_id
            ).first()
            
            if progress:
                logger.info(f"🔄 Updating existing progress for user {user_id}")
                progress.current_field = current_field
                progress.field_type = field_type
                progress.progress_index = progress_index
                progress.updated_at = datetime.utcnow()
            else:
                logger.info(f"🔄 Creating new progress for user {user_id}")
                progress = OnboardingProgress(
                    user_id=user_id,
                    current_field=current_field,
                    field_type=field_type,
                    progress_index=progress_index
                )
                self.session.add(progress)
            
            self.session.commit()
            logger.info(f"✅ Updated onboarding progress for user {user_id}")
            return progress
            
        except Exception as e:
            logger.error(f"❌ Error updating onboarding progress: {str(e)}")
            self.session.rollback()
            raise

    def get_user_onboarding_progress(self, user_id: int) -> Optional[OnboardingProgress]:
        """Get the onboarding progress for a user"""
        logger.debug(f"🔍 Retrieving onboarding progress for user {user_id}")
        progress = self.session.query(OnboardingProgress).filter(
            OnboardingProgress.user_id == user_id
        ).first()
        
        if progress:
            logger.info(f"✅ Found onboarding progress for user {user_id}")
        else:
            logger.info(f"ℹ️ No onboarding progress found for user {user_id}")
            
        return progress

    def get_user_onboarding_fields(self, user_id: int) -> List[OnboardingField]:
        """Get all onboarding fields for a user"""
        logger.debug(f"🔍 Retrieving onboarding fields for user {user_id}")
        fields = self.session.query(OnboardingField).filter(
            OnboardingField.user_id == user_id
        ).all()
        
        logger.info(f"✅ Retrieved {len(fields)} onboarding fields for user {user_id}")
        return fields

    def archive_old_sessions(self, minutes: int = 180):
        """Archive sessions that have been inactive for the specified duration"""
        logger.debug(f"🔄 Starting session archive process (inactive for {minutes} minutes)")
        cutoff_time = datetime.utcnow() - timedelta(minutes=minutes)
        
        old_sessions = self.session.query(ConversationSession).filter(
            and_(
                ConversationSession.status == "active",
                ConversationSession.started_at < cutoff_time
            )
        ).all()
        
        for session in old_sessions:
            logger.info(f"📥 Archiving session {session.id} for user {session.user_id}")
            session.status = "archived"
            session.ended_at = datetime.utcnow()
        
        self.session.commit()
        logger.info(f"✅ Archived {len(old_sessions)} old sessions")

    def get_user_active_session(self, user_id: int) -> Optional[ConversationSession]:
        """Get the active session for a user"""
        logger.debug(f"🔍 Looking up active session for user {user_id}")
        session = self.session.query(ConversationSession).filter(
            and_(
                ConversationSession.user_id == user_id,
                ConversationSession.status == "active"
            )
        ).first()
        
        if session:
            logger.info(f"✅ Found active session for user {user_id}")
        else:
            logger.info(f"ℹ️ No active session found for user {user_id}")
            
        return session

    def update_user(self, user_id: int, **kwargs) -> User:
        """Update user information"""
        logger.debug(f"🔄 Updating user {user_id} with fields: {list(kwargs.keys())}")
        user = self.session.query(User).filter(User.id == user_id).first()
        if user:
            for key, value in kwargs.items():
                if hasattr(user, key):
                    setattr(user, key, value)
            user.updated_at = datetime.utcnow()
            self.session.commit()
            logger.info(f"✅ Updated user {user_id}")
        else:
            logger.warning(f"⚠️ User {user_id} not found for update")
        return user

    def is_onboarding_complete(self, user_id: int) -> bool:
        """Check if all required onboarding fields are filled"""
        logger.debug(f"🔍 Checking onboarding completion for user {user_id}")
        progress = self.get_user_onboarding_progress(user_id)
        if not progress:
            logger.info(f"ℹ️ No onboarding progress found for user {user_id}")
            return False
            
        fields = self.get_user_onboarding_fields(user_id)
        answered_fields = {field.field_name for field in fields}
        
        is_complete = all(
            field_name in answered_fields or get_field(field_name)["optional"]
            for field_name in ONBOARDING_FIELDS.keys()
        )
        
        logger.info(f"✅ Onboarding completion check for user {user_id}: {'complete' if is_complete else 'incomplete'}")
        return is_complete

    def get_session_stats(self, session_id: int) -> Dict[str, Any]:
        """Get statistics about the session"""
        logger.debug(f"📊 Retrieving statistics for session {session_id}")
        session = self.session.query(ConversationSession).filter(
            ConversationSession.id == session_id
        ).first()
        
        if not session:
            logger.warning(f"⚠️ Session {session_id} not found")
            return {}
        
        # Get message counts by sender
        message_counts = self.session.query(
            Message.sender,
            func.count(Message.id)
        ).filter(
            Message.session_id == session_id
        ).group_by(Message.sender).all()
        
        # Get conversation duration
        duration = session.ended_at - session.started_at if session.ended_at else datetime.utcnow() - session.started_at
        
        stats = {
            "total_messages": sum(count for _, count in message_counts),
            "message_counts": dict(message_counts),
            "duration_minutes": duration.total_seconds() / 60,
            "status": session.status
        }
        
        logger.info(f"✅ Retrieved statistics for session {session_id}")
        return stats

    def get_session(self, session_id: int) -> Optional[ConversationSession]:
        """Get a session by ID"""
        try:
            logger.debug(f"🔍 Looking up session: {session_id}")
            session = self.session.query(ConversationSession).filter(
                ConversationSession.id == session_id
            ).first()
            
            if session:
                logger.debug(f"✅ Found session {session_id}")
                return session
            else:
                logger.warning(f"⚠️ Session {session_id} not found")
                return None
                
        except Exception as e:
            logger.error(f"❌ Error retrieving session {session_id}: {str(e)}")
            return None 