"""Unified Context Builder for managing conversation context and onboarding progress."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union
from datetime import datetime
from ..database.models import (
    User,
    ConversationSession,
    Message,
    OnboardingField,
    OnboardingProgress
)
from ..prompts.onboarding import (
    ONBOARDING_SEQUENCE,
    ONBOARDING_FIELDS,
    get_field,
    get_required_fields,
    get_array_fields,
    get_single_fields
)
from ..database.client import DatabaseClient
import json
import logging

logger = logging.getLogger(__name__)

@dataclass
class GrokResponse:
    """Represents a Grok API response with metadata."""
    id: str
    text: str
    metadata: Dict[str, Any]
    timestamp: datetime

@dataclass
class UserContext:
    """User information context."""
    telegram_id: int
    handle: str
    username: Optional[str] = None

@dataclass
class MessageContext:
    """Individual message context."""
    message_id: int
    sender: str
    content: str
    timestamp: datetime
    order_index: int

@dataclass
class FieldValue:
    """Represents a field's value and metadata."""
    value: Union[str, List[str], None]
    is_array: bool
    is_complete: bool = False
    last_updated: Optional[datetime] = None

@dataclass
class OnboardingProgressContext:
    """Tracks onboarding progress with field values and metadata."""
    current_field: Optional[str] = None
    field_type: Optional[str] = None
    progress_index: int = 0
    is_complete: bool = False
    fields: Dict[str, FieldValue] = field(default_factory=dict)

    @property
    def completed_fields(self) -> List[str]:
        """Get list of completed fields."""
        return [
            field_name for field_name, field_value in self.fields.items()
            if field_value.is_complete
        ]

    @property
    def missing_fields(self) -> List[str]:
        """Get list of required fields that are not complete."""
        required_fields = get_required_fields()
        return [
            field for field in required_fields
            if field not in self.completed_fields
        ]

@dataclass
class UnifiedContext:
    """Complete conversation context combining all components."""
    conversation_id: int
    state: str
    created_at: datetime
    user: UserContext
    onboarding_progress: OnboardingProgressContext
    recent_messages: List[MessageContext] = field(default_factory=list)
    current_grok_response: Optional[GrokResponse] = None  # Only store current response

    @property
    def formatted_history(self) -> List[str]:
        """Return formatted conversation history."""
        return [
            f"{msg.sender}: {msg.content}"
            for msg in sorted(self.recent_messages, key=lambda x: x.order_index)
        ]

    def get_field_value(self, field_name: str) -> Union[str, List[str], None]:
        """Get the value of a specific field."""
        field_data = self.onboarding_progress.fields.get(field_name)
        return field_data.value if field_data else None

    def is_field_complete(self, field_name: str) -> bool:
        """Check if a specific field is complete."""
        field_data = self.onboarding_progress.fields.get(field_name)
        return field_data.is_complete if field_data else False

    def to_dict(self) -> Dict[str, Any]:
        """Convert the context to a dictionary format for JSON serialization."""
        return {
            "conversation_id": self.conversation_id,
            "state": self.state,
            "created_at": self.created_at.isoformat(),
            "user": {
                "telegram_id": self.user.telegram_id,
                "handle": self.user.handle,
                "username": self.user.username
            } if self.user else None,
            "onboarding_progress": {
                "current_field": self.onboarding_progress.current_field,
                "field_type": self.onboarding_progress.field_type,
                "progress_index": self.onboarding_progress.progress_index,
                "is_complete": self.onboarding_progress.is_complete
            },
            "recent_messages": [
                {
                    "message_id": msg.message_id,
                    "sender": msg.sender,
                    "content": msg.content,
                    "timestamp": msg.timestamp.isoformat(),
                    "order_index": msg.order_index
                }
                for msg in self.recent_messages
            ],
            "current_grok_response": {
                "id": self.current_grok_response.id,
                "text": self.current_grok_response.text,
                "metadata": self.current_grok_response.metadata,
                "timestamp": self.current_grok_response.timestamp.isoformat()
            } if self.current_grok_response else None
        }

class ContextBuilder:
    """Builds and manages unified conversation context."""

    def __init__(self, db_client: DatabaseClient):
        logger.debug("🔄 Initializing ContextBuilder")
        self.db_client = db_client
        self.array_fields = set(get_array_fields())
        self.single_fields = set(get_single_fields())
        self.required_fields = set(get_required_fields())
        logger.debug("✅ ContextBuilder initialized")

    def get_field_config(self, field_name: str) -> Optional[Dict[str, Any]]:
        """Get the configuration for a specific field from ONBOARDING_FIELDS."""
        return ONBOARDING_FIELDS.get(field_name)

    async def build_context(self, session_id: Union[str, int]) -> UnifiedContext:
        """Build unified context for the current conversation"""
        try:
            logger.debug(f"🔍 Building context for session {session_id}")
            
            # Convert session_id to int if it's a string
            if isinstance(session_id, dict):
                session_id = session_id.get('session_id')
            session_id = int(session_id) if isinstance(session_id, str) else session_id
            
            # Get session info
            session = self.db_client.get_session(session_id)
            if not session:
                logger.error(f"❌ Session {session_id} not found")
                return None
                
            # Get messages
            messages = self.db_client.get_session_history(session_id)
            
            # Get onboarding fields
            fields = self.db_client.get_user_onboarding_fields(session.user_id)
            
            # Get onboarding progress
            progress = self.db_client.get_user_onboarding_progress(session.user_id)
            
            # Build user context
            user_context = UserContext(
                telegram_id=session.user.telegram_id,
                handle=session.user.handle,
                username=session.user.username
            )
            
            # Build onboarding progress context
            onboarding_progress = OnboardingProgressContext(
                current_field=progress.current_field if progress else None,
                field_type=progress.field_type if progress else None,
                progress_index=progress.progress_index if progress else 0,
                is_complete=progress.is_complete if progress else False
            )
            
            # Add field values to onboarding progress
            if fields:
                for field in fields:
                    field_config = self.get_field_config(field.field_name)
                    is_array = field_config.get('is_array', False) if field_config else False
                    onboarding_progress.fields[field.field_name] = FieldValue(
                        value=field.answer,
                        is_array=is_array,
                        is_complete=True,
                        last_updated=field.updated_at
                    )
            
            # Build message contexts
            message_contexts = []
            for idx, msg in enumerate(messages):
                message_contexts.append(MessageContext(
                    message_id=msg.id,
                    sender=msg.sender,
                    content=msg.content,
                    timestamp=msg.created_at,
                    order_index=idx
                ))
            
            # Create unified context
            context = UnifiedContext(
                conversation_id=session.id,
                state=session.status,
                created_at=session.started_at,
                user=user_context,
                onboarding_progress=onboarding_progress,
                recent_messages=message_contexts
            )
            
            logger.debug(f"✅ Successfully built context for session {session_id}")
            return context
            
        except Exception as e:
            logger.error(f"❌ Error building context: {str(e)}")
            raise

    def update_field_value(self, context: UnifiedContext, field_name: str, 
                         new_value: Union[str, List[str]]) -> bool:
        """Update a field value in the context and database.
        
        Returns:
            bool: True if the value was updated, False if it was unchanged or invalid.
        """
        try:
            logger.debug(f"🔄 Updating field value for {field_name}")
            
            field_config = self.get_field_config(field_name)
            if not field_config:
                logger.warning(f"⚠️ No configuration found for field {field_name}")
                return False

            is_array = field_config.get("is_array", False)
            
            # Update database
            success = self.db_client.update_onboarding_field(
                user_id=context.user.telegram_id,
                field_name=field_name,
                answer=new_value
            )
            
            if not success:
                logger.error(f"❌ Failed to update field {field_name} in database")
                return False
                
            # Update context
            if is_array:
                current_values = context.onboarding_progress.fields.get(field_name, FieldValue(value=[], is_array=True)).value or []
                new_values = [new_value] if isinstance(new_value, str) else new_value
                
                # Clean and validate new values
                cleaned_values = []
                for val in new_values:
                    cleaned_val = val.strip()
                    if not cleaned_val:
                        continue
                        
                    # Check for semantic duplicates
                    val_lower = cleaned_val.lower()
                    is_duplicate = any(
                        existing.lower() == val_lower or
                        val_lower in existing.lower() or
                        existing.lower() in val_lower
                        for existing in current_values
                    )
                    
                    if not is_duplicate:
                        cleaned_values.append(cleaned_val)
                        
                if cleaned_values:
                    context.onboarding_progress.fields[field_name] = FieldValue(
                        value=current_values + cleaned_values,
                        is_array=True,
                        is_complete=True,
                        last_updated=datetime.utcnow()
                    )
            else:
                if isinstance(new_value, str):
                    cleaned_value = new_value.strip()
                    if cleaned_value:
                        context.onboarding_progress.fields[field_name] = FieldValue(
                            value=cleaned_value,
                            is_array=False,
                            is_complete=True,
                            last_updated=datetime.utcnow()
                        )
                        
            logger.info(f"✅ Successfully updated field {field_name}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error updating field value: {str(e)}")
            return False

    def get_next_field(self, progress) -> Optional[str]:
        """Get the next field in the onboarding sequence."""
        try:
            logger.debug(f"🔍 Getting next field after {progress.current_field}")
            
            # Get current index in sequence
            current_index = ONBOARDING_SEQUENCE.index(progress.current_field) if progress.current_field in ONBOARDING_SEQUENCE else -1
            
            # Get next field
            next_index = current_index + 1
            if next_index < len(ONBOARDING_SEQUENCE):
                next_field = ONBOARDING_SEQUENCE[next_index]
                logger.debug(f"✅ Found next field: {next_field}")
                return next_field
            else:
                logger.info("ℹ️ No more fields in sequence")
                return None
                
        except ValueError:
            logger.error(f"❌ Current field {progress.current_field} not found in sequence")
            return ONBOARDING_SEQUENCE[0] if ONBOARDING_SEQUENCE else None
        except Exception as e:
            logger.error(f"❌ Error getting next field: {str(e)}")
            return None

    async def add_rag_context(self, query: str, retrieved_docs: List[Dict[str, Any]]) -> None:
        """Add retrieved documents from RAG to the context."""
        try:
            logger.debug("🔄 Adding RAG context")
            self.context["rag_context"] = [
                {
                    "content": doc.get("content", ""),
                    "metadata": doc.get("metadata", {}),
                    "score": doc.get("score", 0.0),
                    "source": doc.get("source", "unknown")
                }
                for doc in retrieved_docs
            ]
            logger.info(f"✅ Added {len(retrieved_docs)} RAG documents to context")
            
        except Exception as e:
            logger.error(f"❌ Error adding RAG context: {str(e)}")
            raise

    async def add_grok_response(self, context: UnifiedContext, grok_response: Dict[str, Any]) -> None:
        """Add a Grok response to the context."""
        try:
            logger.debug("🔄 Adding Grok response to context")
            
            # Create GrokResponse object
            response = GrokResponse(
                id=grok_response["id"],
                text=grok_response["text"],
                metadata=grok_response["metadata"],
                timestamp=datetime.fromisoformat(grok_response["metadata"]["timestamp"])
            )
            
            # Update current response
            context.current_grok_response = response
            
            logger.info(f"✅ Added Grok response {response.id} to context")
            
        except Exception as e:
            logger.error(f"❌ Error adding Grok response to context: {str(e)}")
            raise

    def build_prompt_context(self) -> str:
        """Build a formatted context string for prompts."""
        try:
            logger.debug("🔄 Building prompt context")
            prompt_parts = []

            # Add conversation history
            if self.recent_messages:
                prompt_parts.extend([
                    "Previous conversation:",
                    *self.formatted_history,
                    ""
                ])

            # Add RAG context if available
            if self.context.get("rag_context"):
                prompt_parts.extend([
                    "Relevant retrieved information:",
                    *[f"- {doc['content']} (Source: {doc['source']})" 
                      for doc in self.context["rag_context"]],
                    ""
                ])

            # Add current Grok response if available
            if self.context.get("current_grok_response"):
                prompt_parts.extend([
                    "Additional context from Grok:",
                    f"- {self.context['current_grok_response']['text']}",
                    ""
                ])

            # Add onboarding progress
            prompt_parts.append("Information gathered so far:")
            for field_name, field_value in self.onboarding_progress.fields.items():
                if field_value.is_complete:
                    value = field_value.value
                    if field_value.is_array:
                        value = ", ".join(value)
                    prompt_parts.append(f"- {field_name}: {value}")

            # Add missing fields
            missing_fields = self.onboarding_progress.missing_fields
            if missing_fields:
                prompt_parts.extend([
                    "",
                    "Priority fields to gather (but don't list to user):"
                ])
                for field in missing_fields:
                    field_config = get_field(field)
                    prompt_parts.append(f"- {field}: {field_config['question']}")

                # Add specific guidance
                if len(missing_fields) > 0:
                    first_missing_field = missing_fields[0]
                    field_config = get_field(first_missing_field)
                    prompt_parts.append(
                        f"\nFocus on gathering information about their {first_missing_field} while keeping the conversation natural."
                    )

            logger.info("✅ Built prompt context")
            return "\n".join(prompt_parts)
            
        except Exception as e:
            logger.error(f"❌ Error building prompt context: {str(e)}")
            return "" 