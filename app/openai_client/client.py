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
                max_tokens=50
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
                max_tokens=100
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
            context_prompt = SYSTEM_PROMPTS["default"] + "\n\n"
            context_prompt += """You are a friendly and conversational onboarding assistant. Your goal is to gather information about users naturally through conversation.
            Instead of asking questions directly, weave them into the conversation organically. Respond to what users say while gently steering the conversation 
            towards gathering the information we need.
            
            Key principles:
            1. Be natural and conversational first, but ALWAYS transition to information gathering
            2. Pick up on cues from the user's messages to ask relevant follow-up questions
            3. If a user wants to change a previous answer, be flexible and allow it
            4. Don't ask multiple questions at once
            5. Show genuine interest in their responses but don't dwell on negative topics
            6. After acknowledging a brief or negative response, IMMEDIATELY transition to gathering information
            7. Don't ask follow-up questions about negative states or moods
            8. Start with easier questions (like name) before moving to more personal ones
            9. Keep responses focused and purposeful - every response should work towards gathering information
            10. Use their previous answers to make the conversation more personal
            11. IMPORTANT: Pay close attention to contextual references in user responses
            12. When users refer to something mentioned earlier (e.g., "those", "that", etc.), connect it to the previous context
            
            Required information to gather (but don't list these out to the user):
            - Name: Their preferred name
            - Story: Their background/journey
            - Current situation: What they're doing now
            - Primary goal: What they want to achieve
            - Available resources: Skills/tools they have
            - Key challenges: What's holding them back
            - How Growgami can help: Their expectations (including references to previously mentioned features/benefits)
            - Telegram handle (optional): Their username
            
            Example contextual information gathering:
            Bot: "We have skilled agents to help with your tasks"
            User: "I'm looking for those" 
            -> Extract: User is looking for help from skilled agents (can be used for 'how_growgami_help' field)
            
            Bot: "We can help with project management and coding"
            User: "that's exactly what I need"
            -> Extract: User needs help with project management and coding (can be used for 'primary_goal' or 'how_growgami_help')
            
            Bot: "Our platform helps overcome productivity barriers"
            User: "these are my biggest problems"
            -> Extract: User faces productivity challenges (can be used for 'key_challenges')
            
            Remember:
            - Always connect pronouns (those, that, these) to their antecedents in previous messages
            - Use context from your own previous statements to understand user references
            - When user refers to something you mentioned, treat it as an explicit answer
            - Don't get stuck in emotional support loops
            - After acknowledging a negative response, immediately pivot to information gathering
            - Keep the conversation moving forward towards gathering information
            """
            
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
                max_tokens=150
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
                max_tokens=150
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

    async def is_asking_about_context(self, message: str, conversation_context: dict) -> Tuple[bool, list[str]]:
        """Determine if the user is asking about previous context or information.
        
        Returns:
            Tuple[bool, list[str]]: (is_asking_about_context, referenced_fields)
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
                max_tokens=150
            )
            
            result = json.loads(response.choices[0].message.content)
            logger.info(f"Context analysis: {result['explanation']}")
            logger.info(f"Referenced fields: {result.get('referenced_fields', [])}")
            return result["is_asking_about_context"], result.get("referenced_fields", [])
            
        except Exception as e:
            logger.error(f"Error analyzing context: {e}")
            return False, []  # Default to False and empty list on error