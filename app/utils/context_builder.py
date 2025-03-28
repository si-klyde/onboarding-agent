"""Unified Context Builder for managing conversation context and onboarding progress."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union
from datetime import datetime
from ..database.models import ConversationStatus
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

        # Add current Grok response if available
        if self.current_grok_response:
            prompt_parts.extend([
                "Additional context from Grok:",
                f"- {self.current_grok_response.text}",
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

    def to_dict(self) -> Dict[str, Any]:
        """Convert the context to a dictionary format for JSON serialization."""
        return {
            "conversation_id": self.conversation_id,
            "state": self.state.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "user": {
                "telegram_id": self.user.telegram_id,
                "name": self.user.name,
                "username": self.user.username
            } if self.user else None,
            "onboarding_progress": {
                "current_field": self.onboarding_progress.current_field,
                "is_interrupted": self.onboarding_progress.is_interrupted,
                "last_onboarding_field": self.onboarding_progress.last_onboarding_field,
                "completion_status": self.onboarding_progress.completion_status,
                "fields": {
                    name: {
                        "value": value.value,
                        "is_array": value.is_array,
                        "is_complete": value.is_complete,
                        "last_updated": value.last_updated.isoformat() if value.last_updated else None
                    }
                    for name, value in self.onboarding_progress.fields.items()
                }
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
            "metadata": {},
            "rag_context": [],
            "current_grok_response": None  # Only store current response
        }

    def get_field_config(self, field_name: str) -> Optional[Dict[str, Any]]:
        """Get the configuration for a specific field from ONBOARDING_FIELDS."""
        return ONBOARDING_FIELDS.get(field_name)

    async def build_context(self, session_id: Union[str, int]) -> Dict[str, Any]:
        """Build unified context for the current conversation"""
        try:
            # Convert session_id to int if it's a string
            if isinstance(session_id, dict):
                session_id = session_id.get('session_id')
            session_id = int(session_id) if isinstance(session_id, str) else session_id
            
            # Get session info
            session = self.db_client.get_session(session_id)
            if not session:
                logger.error(f"Session {session_id} not found")
                return None
                
            # Get messages
            messages = self.db_client.get_session_history(session_id)
            
            # Get fields
            fields = self.db_client.get_session_fields(session_id)
            
            # Build context
            metadata = session.metadata or {}
            context = {
                "conversation_id": session.id,
                "state": session.status,
                "created_at": session.started_at,
                "updated_at": session.updated_at,
                "user": {
                    "telegram_id": session.user.telegram_id,
                    "name": session.user.name,
                    "username": session.user.username
                },
                "onboarding_progress": {
                    "current_field": metadata.get("current_field") if isinstance(metadata, dict) else None,
                    "is_interrupted": metadata.get("is_interrupted", False) if isinstance(metadata, dict) else False,
                    "last_onboarding_field": metadata.get("last_onboarding_field") if isinstance(metadata, dict) else None,
                    "completion_status": metadata.get("completion_status", {}) if isinstance(metadata, dict) else {}
                },
                "recent_messages": [
                    {
                        "message_id": msg.id,
                        "sender": msg.sender,
                        "content": msg.content,
                        "timestamp": msg.timestamp,
                        "order_index": idx
                    }
                    for idx, msg in enumerate(messages)
                    if msg.sender == "user"  # Only include user messages in context
                ]
            }
            
            # Add field values
            for field in fields:
                field_name = field.field_name
                if field_name not in context["onboarding_progress"]:
                    context["onboarding_progress"][field_name] = []
                context["onboarding_progress"][field_name].append(field.field_value)
            
            logger.info(f"Built context for session {session_id}")
            return context
            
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
            "metadata": {},
            "rag_context": [],
            "current_grok_response": None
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

        # Process current Grok response if available
        current_grok_response = None
        if raw_context.get("current_grok_response"):
            response_data = raw_context["current_grok_response"]
            current_grok_response = GrokResponse(
                id=response_data["id"],
                text=response_data["text"],
                metadata=response_data["metadata"],
                timestamp=response_data["timestamp"]
            )

        return UnifiedContext(
            conversation_id=raw_context["conversation_id"],
            state=raw_context["state"],
            created_at=raw_context["created_at"],
            updated_at=raw_context["updated_at"],
            user=user,
            onboarding_progress=onboarding_progress,
            recent_messages=messages,
            current_grok_response=current_grok_response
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

    async def add_rag_context(self, query: str, retrieved_docs: List[Dict[str, Any]]) -> None:
        """Add retrieved documents from RAG to the context.
        
        Args:
            query: The query that was used for retrieval
            retrieved_docs: List of documents with their metadata and content
        """
        self.context["rag_context"] = [
            {
                "content": doc.get("content", ""),
                "metadata": doc.get("metadata", {}),
                "score": doc.get("score", 0.0),
                "source": doc.get("source", "unknown")
            }
            for doc in retrieved_docs
        ]

    async def add_grok_response(self, context: UnifiedContext, grok_response: Dict[str, Any]) -> None:
        """Add a Grok response to the context.
        
        Args:
            context: The current unified context
            grok_response: The response from the Grok API
        """
        try:
            # Create GrokResponse object
            response = GrokResponse(
                id=grok_response["id"],
                text=grok_response["text"],
                metadata=grok_response["metadata"],
                timestamp=datetime.fromisoformat(grok_response["metadata"]["timestamp"])
            )
            
            # Update current response
            context.current_grok_response = response
            
            # Update the context dictionary
            self.context["current_grok_response"] = {
                "id": response.id,
                "text": response.text,
                "metadata": response.metadata,
                "timestamp": response.timestamp.isoformat()
            }
            
            logger.info(f"Added Grok response to context: {response.id}")
            
        except Exception as e:
            logger.error(f"Error adding Grok response to context: {str(e)}")
            raise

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
            if not self.get_field_value("name"):
                prompt_parts.append(
                    "\nSince we don't have their name yet, try to naturally ask for it if the conversation allows."
                )
            elif len(missing_fields) > 1:
                prompt_parts.append(
                    f"\nFocus on gathering information about their {missing_fields[0]} while keeping the conversation natural."
                )

        return "\n".join(prompt_parts) 