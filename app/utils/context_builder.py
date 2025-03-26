"""Unified Context Builder for managing conversation context and onboarding progress."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union
from datetime import datetime
from ..database.models import ConversationStatus
from ..prompts.onboarding import (
    ONBOARDING_SEQUENCE,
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
class UserContext:
    """User information context."""
    telegram_id: str
    name: str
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
class OnboardingProgress:
    """Tracks onboarding progress with field values and metadata."""
    fields: Dict[str, FieldValue] = field(default_factory=dict)
    current_field: Optional[str] = None
    is_interrupted: bool = False
    last_onboarding_field: Optional[str] = None
    completion_status: Dict[str, bool] = field(default_factory=dict)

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
    state: ConversationStatus
    created_at: datetime
    updated_at: datetime
    user: UserContext
    onboarding_progress: OnboardingProgress
    recent_messages: List[MessageContext] = field(default_factory=list)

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

    def build_prompt_context(self) -> str:
        """Build a formatted context string for prompts."""
        prompt_parts = []

        # Add conversation history
        if self.recent_messages:
            prompt_parts.extend([
                "Previous conversation:",
                *self.formatted_history,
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
            if not self.get_field_value("name"):
                prompt_parts.append(
                    "\nSince we don't have their name yet, try to naturally ask for it if the conversation allows."
                )
            elif len(missing_fields) > 1:
                prompt_parts.append(
                    f"\nFocus on gathering information about their {missing_fields[0]} while keeping the conversation natural."
                )

        return "\n".join(prompt_parts)

class ContextBuilder:
    """Builds and manages unified conversation context."""

    def __init__(self, db_client: DatabaseClient):
        self.db_client = db_client
        self.array_fields = set(get_array_fields())
        self.single_fields = set(get_single_fields())
        self.required_fields = set(get_required_fields())
        self.context = {
            "session_info": {},
            "onboarding_state": {},
            "conversation_history": [],
            "current_field": None,
            "field_history": {},
            "metadata": {}
        }

    async def build_context(self, session_id: str) -> Dict[str, Any]:
        """Build unified context for the current conversation"""
        try:
            # Get session info
            session = self.db_client.get_session(session_id)
            if not session:
                logger.error(f"Session {session_id} not found")
                return self.context
                
            self.context["session_info"] = {
                "id": session.id,
                "user_id": session.user_id,
                "status": session.status,
                "created_at": session.created_at.isoformat(),
                "updated_at": session.updated_at.isoformat()
            }
            
            # Get onboarding state
            self.context["onboarding_state"] = {
                "current_field": session.metadata.get("current_field"),
                "completed_fields": session.metadata.get("completed_fields", []),
                "required_fields": session.metadata.get("required_fields", []),
                "optional_fields": session.metadata.get("optional_fields", [])
            }
            
            # Get conversation history
            messages = self.db_client.get_session_history(session_id)
            self.context["conversation_history"] = [
                {
                    "id": msg.id,
                    "sender": msg.sender,
                    "content": msg.content,
                    "intent": msg.intent,
                    "timestamp": msg.created_at.isoformat(),
                    "metadata": msg.metadata
                }
                for msg in messages
            ]
            
            # Get field history
            self.context["field_history"] = session.metadata.get("field_history", {})
            
            # Get additional metadata
            self.context["metadata"] = {
                k: v for k, v in session.metadata.items()
                if k not in ["current_field", "completed_fields", "required_fields", "optional_fields", "field_history"]
            }
            
            logger.info(f"Built context for session {session_id}")
            return self.context
            
        except Exception as e:
            logger.error(f"Error building context: {str(e)}")
            return self.context

    def update_context(self, updates: Dict[str, Any]) -> None:
        """Update context with new information"""
        try:
            for key, value in updates.items():
                if key in self.context:
                    if isinstance(self.context[key], dict):
                        self.context[key].update(value)
                    else:
                        self.context[key] = value
                else:
                    self.context[key] = value
                    
            logger.info("Context updated successfully")
            
        except Exception as e:
            logger.error(f"Error updating context: {str(e)}")

    def get_context(self) -> Dict[str, Any]:
        """Get current context"""
        return self.context

    def clear_context(self) -> None:
        """Clear all context"""
        self.context = {
            "session_info": {},
            "onboarding_state": {},
            "conversation_history": [],
            "current_field": None,
            "field_history": {},
            "metadata": {}
        }
        logger.info("Context cleared")

    def build_context_from_raw(self, raw_context: Dict[str, Any]) -> UnifiedContext:
        """Build a unified context from raw database context."""
        # Extract user context
        user = UserContext(
            telegram_id=raw_context["user"]["telegram_id"],
            name=raw_context["user"]["name"],
            username=raw_context["user"].get("username")
        ) if raw_context.get("user") else None

        # Process onboarding progress
        progress = raw_context.get("onboarding_progress", {})
        onboarding_progress = OnboardingProgress(
            current_field=progress.get("current_field"),
            is_interrupted=progress.get("is_interrupted", False),
            last_onboarding_field=progress.get("last_onboarding_field"),
            completion_status=progress.get("completion_status", {})
        )

        # Process field values
        for field_name in ONBOARDING_SEQUENCE:
            field_config = get_field(field_name)
            if not field_config:
                continue

            value = progress.get(field_name)
            is_array = field_config["is_array"]

            # Ensure proper type for array fields
            if is_array and value is not None:
                if isinstance(value, str):
                    value = [value]
                elif not isinstance(value, list):
                    value = []

            # Determine completion status
            is_complete = False
            if value is not None:
                if is_array:
                    is_complete = len(value) > 0
                else:
                    is_complete = bool(value)

            onboarding_progress.fields[field_name] = FieldValue(
                value=value,
                is_array=is_array,
                is_complete=is_complete
            )

        # Process messages
        messages = [
            MessageContext(
                message_id=msg["message_id"],
                sender=msg["sender"],
                content=msg["content"],
                timestamp=msg["timestamp"],
                order_index=msg["order_index"]
            )
            for msg in raw_context.get("recent_messages", [])
        ]

        return UnifiedContext(
            conversation_id=raw_context["conversation_id"],
            state=raw_context["state"],
            created_at=raw_context["created_at"],
            updated_at=raw_context["updated_at"],
            user=user,
            onboarding_progress=onboarding_progress,
            recent_messages=messages
        )

    def update_field_value(self, context: UnifiedContext, field_name: str, 
                         new_value: Union[str, List[str]]) -> bool:
        """Update a field value in the context.
        
        Returns:
            bool: True if the value was updated, False if it was unchanged or invalid.
        """
        field_data = context.onboarding_progress.fields.get(field_name)
        if not field_data:
            return False

        if field_data.is_array:
            # Handle array fields
            current_values = field_data.value or []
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
                field_data.value = current_values + cleaned_values
                field_data.is_complete = True
                field_data.last_updated = datetime.utcnow()
                return True

        else:
            # Handle single-value fields
            if isinstance(new_value, str):
                cleaned_value = new_value.strip()
                if cleaned_value and cleaned_value != field_data.value:
                    field_data.value = cleaned_value
                    field_data.is_complete = True
                    field_data.last_updated = datetime.utcnow()
                    return True

        return False

    def get_next_field(self, context: UnifiedContext) -> Optional[str]:
        """Get the next field to gather information for."""
        current = context.onboarding_progress.current_field
        if not current:
            return context.onboarding_progress.missing_fields[0] if context.onboarding_progress.missing_fields else None

        try:
            current_index = ONBOARDING_SEQUENCE.index(current)
            for field in ONBOARDING_SEQUENCE[current_index + 1:]:
                if field in context.onboarding_progress.missing_fields:
                    return field
            return None
        except ValueError:
            return context.onboarding_progress.missing_fields[0] if context.onboarding_progress.missing_fields else None 