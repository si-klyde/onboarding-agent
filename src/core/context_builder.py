import logging
from typing import List, Dict, Optional, Tuple
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from ..memory.models import Message, OnboardingField, SenderType, ConversationSession
from .onboarding_prompts import ONBOARDING_FIELD_ORDER, ONBOARDING_FIELDS_MAP

logger = logging.getLogger(__name__)

class ContextBuilder:
    """Builds context for prompts based on conversation history and onboarding status."""

    def __init__(self, db: AsyncSession, session_id: str):
        self.db = db
        self.session_id = session_id
        self.messages: List[Message] = []
        self.onboarding_data: Dict[str, Optional[str]] = {}
        # Track fields that were asked but not answered yet
        self.unanswered_fields: List[str] = []

    async def _load_messages(self, limit: int = 20):
        """Loads recent messages for the session."""
        stmt = (
            select(Message)
            .where(Message.session_id == self.session_id)
            .order_by(Message.timestamp.desc())
            .limit(limit)
        )
        result = await self.db.execute(stmt)
        # Reverse to get chronological order
        self.messages = list(result.scalars().all())[::-1]
        logger.debug(f"Loaded {len(self.messages)} messages for session {self.session_id}")

    async def _load_onboarding_data(self):
        """Loads the current values of onboarding fields for the session."""
        stmt = select(OnboardingField).where(OnboardingField.session_id == self.session_id)
        result = await self.db.execute(stmt)
        fields = result.scalars().all()
        # Initialize with all fields as None
        self.onboarding_data = {field_id: None for field_id in ONBOARDING_FIELD_ORDER}
        for field in fields:
            if field.field_name in self.onboarding_data:
                self.onboarding_data[field.field_name] = field.field_value
        logger.debug(f"Loaded onboarding data for session {self.session_id}: {self.onboarding_data}")

    async def build(self, include_messages: bool = True, message_limit: int = 40, include_onboarding_status: bool = True):
        """Loads messages and onboarding data."""
        if include_messages:
            await self._load_messages(limit=message_limit)
        if include_onboarding_status:
            await self._load_onboarding_data()
            # After loading onboarding data, analyze the conversation to find unanswered fields
            await self._identify_unanswered_fields()
    
    async def _identify_unanswered_fields(self):
        """Identifies fields that were previously asked but not answered."""
        self.unanswered_fields = []
        
        if not self.messages:
            return
            
        # Get filled and pending fields
        filled_fields, pending_fields = self.get_onboarding_status()
        
        # We'll track questions asked by the bot and subsequent user responses
        last_field_asked = None
        
        # Process messages chronologically to identify asked but unanswered fields
        for i in range(len(self.messages)):
            msg = self.messages[i]
            
            # When bot asks a question, track which field it might be about
            if msg.sender == SenderType.BOT:
                # A more flexible approach to identify field topics in bot messages
                for field_id, field_info in ONBOARDING_FIELDS_MAP.items():
                    # Check if the field is not filled yet
                    if field_id not in filled_fields:
                        prompt_base = field_info["prompt"].lower()
                        prompt_keywords = self._extract_core_keywords(prompt_base)
                        msg_content = msg.content.lower()
                        
                        # If message contains key indicators of this field topic
                        if self._message_matches_field_theme(msg_content, prompt_keywords, field_id):
                            last_field_asked = field_id
                            logger.debug(f"Detected question about field '{field_id}' in bot message")
                            break
            
            # When user responds, check if that field remains unfilled
            elif msg.sender == SenderType.USER and last_field_asked:
                # If the field is still None or unfilled after this user message
                if self.onboarding_data.get(last_field_asked) is None:
                    # If not already in unanswered_fields, add it
                    if last_field_asked not in self.unanswered_fields:
                        self.unanswered_fields.append(last_field_asked)
                
                # Reset for next question
                last_field_asked = None
                
        logger.debug(f"Identified unanswered fields: {self.unanswered_fields}")
    
    def _extract_core_keywords(self, prompt: str) -> list:
        """Extract core keywords from a prompt to help identify questions about the same topic."""
        # Map fields to their core keywords
        field_keywords = {
            "display_name": ["name", "call you", "call u"],
            "user_type": ["client", "service", "work", "working", "hire", "job", "role", "reaching out as"],
            "tell_us_your_story": ["background", "journey", "story", "experience", "brought you here", "what led you"],
            "current_situation": ["current", "role", "situation", "job title", "project", "what are you doing", "what do you do"],
            "primary_goal": ["goal", "objective", "aim", "trying to achieve", "want to accomplish", "main focus"],
            "available_resources": ["resource", "asset", "skill", "network", "budget", "tool", "have available"],
            "key_challenges": ["challenge", "obstacle", "problem", "issue", "facing", "struggle", "difficult"],
            "how_can_growgami_help": ["help", "support", "assist", "growgami", "we can", "i can", "service"],
            "telegram_handle": ["telegram", "username", "contact", "stay connected", "reach you"]
        }
        
        # Find which field this prompt is for
        for field_id, keywords in field_keywords.items():
            if any(kw in prompt.lower() for kw in keywords):
                return keywords
                
        # Fallback: tokenize and return key words (nouns, verbs) from the prompt
        words = prompt.lower().split()
        stopwords = ["a", "an", "the", "and", "or", "but", "if", "is", "are", "be", "to", "for", "in", "on", "at", "by", "with"]
        return [w for w in words if len(w) > 3 and w not in stopwords]
    
    def _message_matches_field_theme(self, message: str, keywords: list, field_id: str) -> bool:
        """Check if a message matches the theme of a particular field."""
        # For specific fields, use custom logic
        if field_id == "display_name" and any(kw in message for kw in ["name", "call you", "call u", "what should i call"]):
            return True
        elif field_id == "user_type" and any(kw in message for kw in ["client", "looking for services", "working with", "interested in working"]):
            return True
        
        # Default: check if a sufficient number of keywords are present
        matches = sum(1 for kw in keywords if kw in message)
        return matches >= min(2, len(keywords) // 2)  # At least 2 matches or half the keywords

    def get_conversation_history_prompt(self) -> str:
        """Formats the loaded messages into a simple string prompt."""
        history = []
        for msg in self.messages:
            sender = "User" if msg.sender == SenderType.USER else "Assistant"
            history.append(f"{sender}: {msg.content}")
        return "\n".join(history)

    def get_onboarding_status(self) -> Tuple[Dict[str, Optional[str]], List[str]]:
        """Returns the dictionary of filled fields and a list of pending field IDs."""
        filled_fields = {k: v for k, v in self.onboarding_data.items() if v is not None}
        pending_fields = [field_id for field_id in ONBOARDING_FIELD_ORDER if self.onboarding_data.get(field_id) is None]
        return filled_fields, pending_fields
    
    def get_unanswered_fields(self) -> List[str]:
        """Returns a list of fields that were previously asked but not answered.
        This excludes fields that were explicitly marked as [SKIPPED]."""
        # Filter out any fields that were explicitly skipped (have [SKIPPED] value)
        return [field_id for field_id in self.unanswered_fields 
                if field_id in self.onboarding_data and self.onboarding_data[field_id] is None]

    def get_next_pending_field(self) -> Optional[str]:
        """Returns the ID of the next onboarding field that needs to be filled."""
        _, pending_fields = self.get_onboarding_status()
        return pending_fields[0] if pending_fields else None

    def get_next_prompt(self) -> Optional[str]:
        """Gets the base prompt text for the next pending onboarding question.
        
        Note: This returns the raw prompt template that should be used as guidance,
        not verbatim text. The bot should create contextual variations of this question
        that naturally flow from the conversation, while preserving the core information need.
        """
        next_field_id = self.get_next_pending_field()
        if next_field_id:
            return ONBOARDING_FIELDS_MAP[next_field_id]["prompt"]
        return None

    def format_prompt_for_scoring(self, user_message: str, fields_to_score: List[str]) -> str:
        """Creates a prompt for the LLM to identify the most relevant field based on topic/intent."""
        conversation_history = self.get_conversation_history_prompt()
        filled_fields, pending_fields = self.get_onboarding_status()
        next_field = pending_fields[0] if pending_fields else None
        
        fields_text = ""
        for field_id in fields_to_score: 
            field_info = ONBOARDING_FIELDS_MAP.get(field_id)
            if field_info:
                status = ""
                if field_id in filled_fields:
                    status = " [ALREADY FILLED]"
                elif field_id == next_field:
                    status = " [NEXT IN SEQUENCE]"
                fields_text += f"{field_id}{status}: {field_info['prompt']}\n"

        prompt = (
            f"You are an intelligent assistant analyzing a conversation for an onboarding process. Your primary task is to determine which ONBOARDING FIELD the user's latest message is **most relevant** to, considering the topic, user intent, and conversation history. The goal is to identify the field the user is likely addressing or discussing, even if their message isn't a complete answer.\n\n"
            f"Conversation History (for context):\n---\n{conversation_history}\n---\n"
            f"User's Latest Message:\n---\n{user_message}\n---\n\n"
            f"Onboarding Fields & Their Purpose (Consider ALL):\n{fields_text}\n"
            f"Analysis Steps:\n"
            f"1.  **Analyze User Message:** What is the core topic, subject, or intent of the 'User\'s Latest Message'?\n"
            f"2.  **Check Relevance to Fields:** Does this core topic strongly relate to the purpose or question of any *single* 'Onboarding Field' listed above? Consider synonyms and related concepts.\n"
            f"3.  **Consider History:** Does the 'Conversation History' suggest this message is a direct continuation of, or a correction related to, one specific field\'s topic?\n\n"
            f"Decision Guidance:\n"
            f"- **Match if Relevant:** If the message is clearly *about* the topic of one specific field (even if incomplete, tangential, or a correction like 'actually...'), respond with that field\'s ID.\n"
            f"- **Prioritize Explicit Correction:** If the user explicitly corrects info for a field (e.g., 'my name is X, not Y'), match that field ID.\n"
            f"- **Consider All Fields:** Check against ALL fields, even already filled ones. Users may provide information for any field at any time.\n"
            f"- **Current Focus:** While checking all fields, give slightly higher relevance to '{next_field}' if it's equally relevant as another field, as this is the next field in the onboarding sequence.\n"
            f"- **No Match if:**\n"
            f"    - Ambiguous (could equally relate to multiple fields).\n"
            f"    - Purely conversational filler (greetings, 'ok', 'hmm', 'thanks').\n"
            f"    - A direct question *to the bot* (e.g., 'who are you?', 'what next?').\n"
            f"    - An explicit refusal to answer (e.g., 'skip', 'none', 'pass'). -> Let extraction handle refusal.\n"
            f"    - Completely unrelated to any onboarding topic.\n"
            f"If no single field is clearly the most relevant according to these guidelines, respond with the exact word 'None'.\n\n"
            f"Respond ONLY with the single most relevant field ID string OR the word 'None'."
        )
        return prompt

print("ContextBuilder class defined with unanswered fields tracking.") 