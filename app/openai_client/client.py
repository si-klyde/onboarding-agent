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
from app.prompts.extraction import EXTRACTION_PROMPTS
from app.prompts.context import CONTEXT_PROMPTS
from typing import Optional, Dict, Tuple
import json

logger = logging.getLogger(__name__)

class OpenAIClient:
    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
        self.model = "gpt-4o-mini"

    async def detect_intent(self, message: str, conversation_history: list[str] = None) -> str:
        """Detect if the message is onboarding-related or casual conversation."""
        try:
            logger.info(f"🤔 Analyzing message intent: '{message}'")
            
            # Build context from conversation history
            context = ""
            if conversation_history:
                context = "Previous conversation:\n" + "\n".join(conversation_history) + "\n\n"
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPTS["intent_detection"]},
                    {"role": "user", "content": f"{context}Current message: {message}"}
                ],
                max_tokens=500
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

    async def process_message(self, message: str, is_onboarding: bool,
                            conversation_context: dict, conversation_history: list[str],
                            should_remind_onboarding: bool = False) -> str:
        """Process a message with appropriate context"""
        try:
            logger.info(f"Processing message with context: onboarding={is_onboarding}, remind={should_remind_onboarding}")
            
            # Build context prompt
            context_prompt = SYSTEM_PROMPTS["process_message"] + "\n\n"
            
            # Add conversation history
            if conversation_history:
                context_prompt += "Previous conversation:\n" + "\n".join(conversation_history) + "\n\n"
            
            # Add onboarding context
            progress = conversation_context.get("onboarding_progress", {})
            completed_fields = [f for f, v in progress.items() 
                             if v and f not in ["current_field", "is_interrupted", "last_onboarding_field", "completion_status"]]
            missing_fields = [f for f in ONBOARDING_SEQUENCE 
                            if f not in completed_fields and not get_field(f)["optional"]]
            
            context_prompt += f"\nInformation gathered so far:\n"
            for field in completed_fields:
                context_prompt += f"- {field}: {progress.get(field)}\n"
            
            if missing_fields:
                context_prompt += f"\nPriority fields to gather (but don't list to user):\n"
                for field in missing_fields:
                    field_config = get_field(field)
                    context_prompt += f"- {field}: {field_config['question']}\n"
                
                # Add specific guidance based on conversation state
                if not progress.get("name"):
                    context_prompt += "\nSince we don't have their name yet, try to naturally ask for it if the conversation allows.\n"
                elif len(missing_fields) > 1:
                    context_prompt += f"\nFocus on gathering information about their {missing_fields[0]} while keeping the conversation natural.\n"
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": context_prompt},
                    {"role": "user", "content": message}
                ],
                temperature=0.7,
                max_tokens=500
            )
            
            bot_response = response.choices[0].message.content
            logger.info(f"Generated response: '{bot_response}'")
            return bot_response
            
        except Exception as e:
            logger.error(f"Error processing message: {str(e)}")
            return "I apologize, but I encountered an error processing your message. Could you please try again?"

    async def process_onboarding_response(self, message: str, conversation_context: dict, fields_to_extract: list[str] = None) -> Dict[str, str]:
        """Process a user's message and extract any relevant onboarding information.
        
        Args:
            message: The message to process
            conversation_context: The current conversation context
            fields_to_extract: Optional list of fields to extract. If None, extract all fields.
        """
        try:
            logger.info(f"Processing message for onboarding information: '{message}'")
            
            # Build the system prompt
            system_prompt = EXTRACTION_PROMPTS["onboarding_info"]
            
            # Add context about what we already know
            progress = conversation_context.get("onboarding_progress", {})
            if progress:
                system_prompt += "\n\nInformation we already have:\n"
                for field, value in progress.items():
                    if field not in ["current_field", "is_interrupted", "last_onboarding_field", "completion_status"] and value:
                        system_prompt += f"- {field}: {value}\n"
            
            # If fields_to_extract is specified, add it to the prompt
            if fields_to_extract:
                system_prompt += f"\nOnly extract information for these fields: {', '.join(fields_to_extract)}"
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message}
                ],
                temperature=0.3,  # Lower temperature for more focused extraction
                max_tokens=500
            )
            
            # Parse the response as JSON
            try:
                extracted_info = eval(response.choices[0].message.content)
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
            except Exception as e:
                logger.error(f"Error parsing extracted information: {str(e)}")
                return {}
            
        except Exception as e:
            logger.error(f"Error processing onboarding response: {str(e)}")
            return {}

    async def is_asking_about_context(self, message: str, conversation_context: dict) -> Tuple[bool, list[str], bool, bool]:
        """Determine if the user is asking about previous context or information.
        
        Returns:
            Tuple[bool, list[str], bool, bool]: (is_asking_about_context, referenced_fields, is_clarification, is_difficulty)
        """
        messages = [
            {"role": "system", "content": CONTEXT_PROMPTS["context_analysis"]},
            {"role": "user", "content": f"Message: {message}\nContext: {conversation_context}"}
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,  # Low temperature for consistent results
                max_tokens=500
            )
            
            result = json.loads(response.choices[0].message.content)
            logger.info(f"Context analysis: {result['explanation']}")
            logger.info(f"Referenced fields: {result.get('referenced_fields', [])}")
            logger.info(f"Is clarification: {result.get('is_clarification', False)}")
            logger.info(f"Is difficulty: {result.get('is_difficulty', False)}")
            return (
                result["is_asking_about_context"],
                result.get("referenced_fields", []),
                result.get("is_clarification", False),
                result.get("is_difficulty", False)
            )
            
        except Exception as e:
            logger.error(f"Error analyzing context: {e}")
            return False, [], False, False  # Default values on error