import logging
from openai import OpenAI
from app.prompts.system import SYSTEM_PROMPTS
from app.prompts.onboarding import (
    ONBOARDING_FIELDS,
    ONBOARDING_SEQUENCE,
    get_field,
    get_required_fields,
    get_array_fields,
    get_single_fields
)
from app.prompts.context import CONTEXT_PROMPTS
from app.utils.context_builder import UnifiedContext
from typing import Optional, Dict, Tuple, List, Any
import json
from app.prompts.intent import INTENT_PROMPTS
from app.prompts.extraction_fields import build_extraction_prompt

logger = logging.getLogger(__name__)

class OpenAIClient:
    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
        self.model = "gpt-4o-mini"
        # Define token limits for different types of calls
        self.token_limits = {
            "intent_detection": 1000,  # Simple intent detection
            "message_processing": 2000,  # General message processing
            "onboarding_extraction": 2000,  # Field extraction
            "context_analysis": 2000,  # Context analysis
            "message_evaluation": 3000  # Detailed message evaluation
        }

    async def detect_intent(self, message: str, context: UnifiedContext = None) -> str:
        """Detect if the message is onboarding-related or casual conversation."""
        try:
            logger.info(f"🤔 Analyzing message intent: '{message}'")
            
            # Build context from conversation history if available
            context_str = ""
            if context and context.recent_messages:
                context_str = "Previous conversation:\n" + "\n".join(context.formatted_history) + "\n\n"
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPTS["intent_detection"]},
                    {"role": "user", "content": f"{context_str}Current message: {message}"}
                ],
                max_tokens=self.token_limits["intent_detection"]
            )
            
            intent = response.choices[0].message.content.lower().strip()
            logger.info(f"📊 Primary Intent Detection: '{message}' → {intent}")
            logger.info(f"💭 Reasoning: {response.choices[0].message.content}")
            return intent
            
        except Exception as e:
            logger.error(f"Error in intent detection: {e}")
            return "casual"  # Default to casual on error

    async def detect_memory_requirements(self, message: str, is_onboarding: bool) -> list[str]:
        """Detect which types of memory/knowledge are needed for the message."""
        try:
            logger.info(f"🧠 Analyzing memory requirements for: '{message}'")
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPTS["secondary_intent_detection"]},
                    {"role": "user", "content": f"Message: '{message}'\nIs onboarding-related: {is_onboarding}"}
                ],
                max_tokens=500
            )
            
            memory_types = [t.strip() for t in response.choices[0].message.content.split(',')]
            logger.info(f"📚 Memory Requirements: '{message}' → {memory_types}")
            logger.info(f"💭 Reasoning: {response.choices[0].message.content}")
            return memory_types
            
        except Exception as e:
            logger.error(f"Error in memory requirement detection: {e}")
            return ["short_term"]  # Default to short-term memory on error

    async def process_message(self, message: str, context: UnifiedContext,
                            should_remind_onboarding: bool = False) -> str:
        """Process a message with appropriate context"""
        try:
            logger.info(f"Processing message with context: remind={should_remind_onboarding}")
            
            # Build context prompt using the context builder's format
            context_prompt = SYSTEM_PROMPTS["process_message"] + "\n\n"
            
            # Add formatted context
            if context:
                prompt_parts = []
                
                # Add conversation history
                if context.recent_messages:
                    prompt_parts.extend([
                        "Previous conversation:",
                        *context.formatted_history,
                        ""
                    ])
                
                # Add onboarding progress
                if context.onboarding_progress:
                    prompt_parts.append("Information gathered so far:")
                    for field_name, field_value in context.onboarding_progress.fields.items():
                        if field_value.is_complete:
                            value = field_value.value
                            if field_value.is_array:
                                value = ", ".join(value)
                            prompt_parts.append(f"- {field_name}: {value}")
                    
                    # Add missing fields
                    missing_fields = context.onboarding_progress.missing_fields
                    if missing_fields:
                        prompt_parts.extend([
                            "",
                            "Priority fields to gather (but don't list to user):"
                        ])
                        for field in missing_fields:
                            field_config = get_field(field)
                            if field_config:
                                prompt_parts.append(f"- {field}: {field_config['question']}")
                
                context_prompt += "\n".join(prompt_parts)
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": context_prompt},
                    {"role": "user", "content": message}
                ],
                temperature=0.7,
                max_tokens=self.token_limits["message_processing"]
            )
            
            bot_response = response.choices[0].message.content
            logger.info(f"Generated response: '{bot_response}'")
            return bot_response
            
        except Exception as e:
            logger.error(f"Error processing message: {str(e)}")
            return "I apologize, but I encountered an error processing your message. Could you please try again?"

    async def process_onboarding_response(self, message: str, context: UnifiedContext,
                                        fields_to_extract: List[str] = None) -> Dict[str, Any]:
        """Process a user's message and extract any relevant onboarding information."""
        try:
            logger.info(f"Processing message for onboarding information: '{message}'")
            
            # If no specific fields are requested, use missing fields from context
            if not fields_to_extract:
                fields_to_extract = context.onboarding_progress.missing_fields
            
            # Build the extraction prompt using our modular system
            system_prompt = build_extraction_prompt(
                fields_to_extract=fields_to_extract,
                context=context.to_dict()
            )
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message}
                ],
                temperature=0.3,  # Lower temperature for more focused extraction
                max_tokens=self.token_limits["onboarding_extraction"]
            )
            
            # Parse the response as JSON
            try:
                extracted_info = json.loads(response.choices[0].message.content)
                if extracted_info:
                    # Filter out fields that weren't requested
                    if fields_to_extract:
                        extracted_info = {k: v for k, v in extracted_info.items() if k in fields_to_extract}
                    
                    logger.info(f"Successfully extracted information: {extracted_info}")
                    
                    # Extra validation for name field
                    if "name" in extracted_info:
                        name = extracted_info["name"].strip()
                        logger.info(f"Extracted name: {name}")
                        if not name or len(name) < 2:  # Basic validation
                            logger.warning("Invalid name extracted, removing from results")
                            del extracted_info["name"]
                else:
                    logger.info("No relevant information found in message")
                return extracted_info
            except json.JSONDecodeError as e:
                logger.error(f"Error parsing extracted information: {str(e)}")
                return {}
            
        except Exception as e:
            logger.error(f"Error processing onboarding response: {str(e)}")
            return {}

    async def is_asking_about_context(self, message: str, context: UnifiedContext) -> Tuple[bool, List[str], bool, bool, bool]:
        """Analyze if the user is asking about or referencing previous context."""
        try:
            # Build context prompt
            context_prompt = CONTEXT_PROMPTS["context_analysis"]
            
            # Add conversation history
            if context.recent_messages:
                context_prompt += "\n\nPrevious conversation:\n" + "\n".join(context.formatted_history)
            
            # Add current onboarding progress
            completed_fields = context.onboarding_progress.completed_fields
            if completed_fields:
                context_prompt += "\n\nInformation we have:\n"
                for field in completed_fields:
                    value = context.get_field_value(field)
                    if isinstance(value, list):
                        value = ", ".join(value)
                    context_prompt += f"- {field}: {value}\n"
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": context_prompt},
                    {"role": "user", "content": message}
                ],
                temperature=0.3,
                max_tokens=self.token_limits["context_analysis"]
            )
            
            try:
                result = json.loads(response.choices[0].message.content)
                return (
                    result["is_asking_about_context"],
                    result.get("referenced_fields", []),
                    result.get("is_clarification", False),
                    result.get("is_difficulty", False),
                    result.get("should_query_grok", False)
                )
            except Exception as e:
                logger.error(f"Error parsing context analysis result: {str(e)}")
                return False, [], False, False, False
            
        except Exception as e:
            logger.error(f"Error analyzing context reference: {str(e)}")
            return False, [], False, False, False

    async def classify_intent(self, message: str, context: Dict) -> Dict[str, Any]:
        """Classify the intent(s) of a message using GPT-4.
        
        Returns a dict containing:
        - primary_intent: The most confident intent
        - all_intents: List of all detected intents with confidence scores
        - conversation_context: Any relevant conversation-level context
        """
        try:
            # Get the prompt template
            prompt_template = INTENT_PROMPTS["intent_classification"]
                
            # Format the prompt with context
            context_str = json.dumps(context, indent=2) if context else "{}"
            prompt = prompt_template.replace("{context}", context_str).replace("{message}", message)
            
            # Call GPT-4 with the prompt
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": prompt}
                ],
                temperature=0.2  # Low temperature for more consistent classification
            )
            
            # Parse the response
            try:
                content = response.choices[0].message.content
                logger.info(f"Raw response from OpenAI: {content}")
                
                # Try to find JSON in the response
                start_idx = content.find('{')
                end_idx = content.rfind('}')
                if start_idx >= 0 and end_idx > start_idx:
                    json_str = content[start_idx:end_idx + 1]
                    result = json.loads(json_str)
                else:
                    raise ValueError("No JSON found in response")
                
                # Ensure we have all required fields
                if not isinstance(result.get("intents"), list):
                    raise ValueError("Response missing intents array")
                    
                # Sort intents by confidence
                intents = sorted(result["intents"], key=lambda x: x.get("confidence", 0), reverse=True)
                
                return {
                    "primary_intent": intents[0]["intent"] if intents else "CASUAL_CHAT",
                    "all_intents": intents,
                    "conversation_context": result.get("conversation_context", {}),
                    "reasoning": result.get("reasoning", "No reasoning provided")
                }
                
            except Exception as e:
                logger.error(f"Error parsing intent classification response: {str(e)}")
                return {
                    "primary_intent": "CASUAL_CHAT",
                    "all_intents": [{
                        "intent": "CASUAL_CHAT",
                        "confidence": 0.5,
                        "reasoning": "Error parsing response, defaulting to casual chat"
                    }],
                    "conversation_context": {},
                    "reasoning": f"Error parsing response: {str(e)}"
                }
            
        except Exception as e:
            logger.error(f"Error classifying intent: {str(e)}")
            return {
                "primary_intent": "CASUAL_CHAT",
                "all_intents": [{
                    "intent": "CASUAL_CHAT",
                    "confidence": 0.5,
                    "reasoning": "Error in classification, defaulting to casual chat"
                }],
                "conversation_context": {},
                "reasoning": f"Error occurred: {str(e)}"
            }

    async def evaluate_message(self, message: str, prompt: str, context: Dict) -> Dict[str, Any]:
        """Evaluate a message against a specific field using GPT-4.
        
        Args:
            message: The message to evaluate
            prompt: The evaluation prompt
            context: Additional context for evaluation
            
        Returns:
            Dict containing:
            - evaluation: Dict with score, confidence, reasoning, and extracted_value
            - context: Any relevant context from the evaluation
        """
        try:
            # Call GPT-4 with the prompt
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": prompt}
                ],
                temperature=0.2,  # Low temperature for more consistent evaluation
                max_tokens=self.token_limits["message_evaluation"]
            )
            
            # Parse the response
            try:
                content = response.choices[0].message.content
                logger.info(f"Raw evaluation response: {content}")
                
                # Try to find JSON in the response
                start_idx = content.find('{')
                end_idx = content.rfind('}')
                if start_idx >= 0 and end_idx > start_idx:
                    json_str = content[start_idx:end_idx + 1]
                    result = json.loads(json_str)
                else:
                    logger.error("No JSON found in response")
                    return {
                        "evaluation": {
                            "score": 0.0,
                            "confidence": 0.0,
                            "reasoning": "Failed to parse response",
                            "extracted_value": None
                        }
                    }
                
                # Validate and normalize the result
                evaluation = {
                    "score": float(result.get("score", 0.0)),
                    "confidence": float(result.get("confidence", 0.0)),
                    "reasoning": str(result.get("reasoning", "No reasoning provided")),
                    "extracted_value": result.get("extracted_value")
                }
                
                # Clamp scores between 0 and 1
                evaluation["score"] = max(0.0, min(1.0, evaluation["score"]))
                evaluation["confidence"] = max(0.0, min(1.0, evaluation["confidence"]))
                
                logger.info(f"Message evaluation: score={evaluation['score']:.2f}, confidence={evaluation['confidence']:.2f}")
                logger.info(f"Reasoning: {evaluation['reasoning']}")
                
                return {
                    "evaluation": evaluation,
                    "context": context
                }
                
            except json.JSONDecodeError as e:
                logger.error(f"Error parsing evaluation response: {str(e)}")
                return {
                    "evaluation": {
                        "score": 0.0,
                        "confidence": 0.0,
                        "reasoning": "Failed to parse response",
                        "extracted_value": None
                    }
                }
            
        except Exception as e:
            logger.error(f"Error in message evaluation: {str(e)}")
            return {
                "evaluation": {
                    "score": 0.0,
                    "confidence": 0.0,
                    "reasoning": f"Error during evaluation: {str(e)}",
                    "extracted_value": None
                }
            }