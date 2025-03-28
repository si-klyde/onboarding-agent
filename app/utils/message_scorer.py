"""Message scoring system for evaluating message quality and relevance for field answers."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import logging
from datetime import datetime

from app.openai_client.client import OpenAIClient
from app.prompts.onboarding import ONBOARDING_FIELDS, get_field, get_array_fields, get_single_fields
from app.utils.context_builder import UnifiedContext, OnboardingProgress, FieldValue

logger = logging.getLogger(__name__)

@dataclass
class MessageScore:
    """Score and metadata for a message evaluation."""
    field_name: str
    score: float  # 0.0 to 1.0
    confidence: float  # 0.0 to 1.0
    reasoning: str
    extracted_value: Optional[Union[str, List[str]]] = None
    is_array: bool = False
    timestamp: datetime = datetime.utcnow()

class MessageScorer:
    """Evaluates message quality and relevance for field answers."""
    
    def __init__(self, openai_client: OpenAIClient):
        self.openai_client = openai_client
        self.array_fields = set(get_array_fields())
        self.single_fields = set(get_single_fields())
    
    async def score_message(self, 
                          message: str, 
                          context: UnifiedContext,
                          current_field: Optional[str] = None) -> List[MessageScore]:
        """Score a message against all relevant fields.
        
        Args:
            message: The message to evaluate
            context: The unified conversation context
            current_field: The current field we're collecting (if any)
            
        Returns:
            List of MessageScore objects, sorted by score
        """
        scores = []
        
        # If we have a current field, prioritize scoring against it
        fields_to_score = [current_field] if current_field else []
        
        # Add other incomplete fields
        fields_to_score.extend([
            field_name for field_name, field_value in context.onboarding_progress.fields.items()
            if not field_value.is_complete
        ])
        
        # Remove duplicates while preserving order
        fields_to_score = list(dict.fromkeys(fields_to_score))
        
        # Score against each field
        for field_name in fields_to_score:
            field_config = get_field(field_name)
            if not field_config:
                continue
                
            score = await self._evaluate_field_answer(
                message=message,
                field_name=field_name,
                field_config=field_config,
                context=context
            )
            
            if score and score.score > 0.5:  # Only include high-quality matches
                scores.append(score)
        
        # Sort by score
        return sorted(scores, key=lambda x: x.score, reverse=True)
    
    async def _evaluate_field_answer(self,
                                  message: str,
                                  field_name: str,
                                  field_config: Dict,
                                  context: UnifiedContext) -> Optional[MessageScore]:
        """Evaluate if a message is a good answer for a specific field."""
        try:
            # Build evaluation prompt
            prompt = self._build_evaluation_prompt(
                message=message,
                field_name=field_name,
                field_config=field_config,
                context=context
            )
            
            # Get evaluation from OpenAI
            response = await self.openai_client.evaluate_message(
                message=message,
                prompt=prompt,
                context=context.to_dict()  # Convert UnifiedContext to dict for API
            )
            
            # Parse response
            result = response.get("evaluation", {})
            
            # Handle array vs single value fields
            is_array = field_name in self.array_fields
            extracted_value = result.get("extracted_value")
            if is_array and isinstance(extracted_value, str):
                extracted_value = [extracted_value]
            
            return MessageScore(
                field_name=field_name,
                score=float(result.get("score", 0.0)),
                confidence=float(result.get("confidence", 0.0)),
                reasoning=result.get("reasoning", ""),
                extracted_value=extracted_value,
                is_array=is_array
            )
            
        except Exception as e:
            logger.error(f"Error evaluating message for field {field_name}: {str(e)}")
            return None
    
    def _build_evaluation_prompt(self,
                               message: str,
                               field_name: str,
                               field_config: Dict,
                               context: UnifiedContext) -> str:
        """Build the prompt for evaluating a message against a field."""
        prompt_parts = [
            f"Evaluate if the following message is a good answer for the field '{field_name}'.",
            f"\nField Question: {field_config['question']}",
            f"Field Purpose: {field_config['why']}",
            f"Field Type: {'Array' if field_config['is_array'] else 'Single'}",
            f"Required: {'Yes' if not field_config['optional'] else 'No'}",
        ]
        
        # Add context about current progress
        progress = context.onboarding_progress
        prompt_parts.extend([
            "\nCurrent Progress:",
            f"Current Field: {progress.current_field or 'None'}",
            f"Last Field: {progress.last_onboarding_field or 'None'}",
            "Completed Fields:",
            *[f"- {field}" for field in progress.completed_fields]
        ])
        
        # Add recent conversation history
        if context.recent_messages:
            prompt_parts.extend([
                "\nRecent Conversation:",
                *[f"{msg.sender}: {msg.content}" 
                  for msg in sorted(context.recent_messages, key=lambda x: x.order_index)[-3:]]  # Last 3 messages
            ])
        
        prompt_parts.extend([
            f"\nMessage to Evaluate: {message}",
            "\nProvide a JSON response with:",
            "1. score (0.0-1.0): How well the message answers the field",
            "2. confidence (0.0-1.0): Confidence in the evaluation",
            "3. reasoning: Explanation of the score",
            "4. extracted_value: The actual value extracted from the message"
        ])
        
        return "\n".join(prompt_parts) 