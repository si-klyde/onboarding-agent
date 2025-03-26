from enum import Enum
import re
from typing import Dict, List, Tuple
import json
import logging

from app.openai_client.client import OpenAIClient

logger = logging.getLogger(__name__)

class IntentType(Enum):
    ONBOARDING_FIELD_ANSWER = "onboarding_field_answer"  # Explicit responses to required fields
    ONBOARDING_FIELD_QUERY = "onboarding_field_query"    # Questions about onboarding fields
    CASUAL_CHAT = "casual_chat"                          # Free-form conversation, crypto Twitter
    COMPANY_KNOWLEDGE = "company_knowledge"              # Questions about company/policies
    SOCIAL_MEDIA_TRENDING = "social_media_trending"      # Current events, crypto trends
    CLARIFICATION_FEEDBACK = "clarification_feedback"    # Follow-ups, corrections, confirmations

class IntentClassifier:
    """Hybrid intent classifier combining rule-based and ML approaches"""
    
    def __init__(self, openai_client: OpenAIClient):
        self.openai_client = openai_client
        self._init_rules()
    
    def _init_rules(self):
        """Initialize rule-based patterns"""
        self.rules = {
            IntentType.ONBOARDING_FIELD_QUERY: [
                r"(?i)what do you mean by",
                r"(?i)can you explain what",
                r"(?i)i don't understand what",
                r"(?i)what is meant by",
                r"(?i)clarify what",
            ],
            IntentType.CLARIFICATION_FEEDBACK: [
                r"(?i)that's not what i meant",
                r"(?i)let me correct",
                r"(?i)actually",
                r"(?i)no, i meant",
                r"(?i)is that correct",
            ],
            IntentType.SOCIAL_MEDIA_TRENDING: [
                r"(?i)bitcoin",
                r"(?i)ethereum",
                r"(?i)crypto",
                r"(?i)market",
                r"(?i)trending",
                r"(?i)twitter",
            ],
            IntentType.COMPANY_KNOWLEDGE: [
                r"(?i)company policy",
                r"(?i)procedure",
                r"(?i)guideline",
                r"(?i)how do we",
                r"(?i)what is the process",
            ],
            # Add more patterns as needed
        }
        
        # Compile regex patterns
        self.compiled_rules = {
            intent: [re.compile(pattern) for pattern in patterns]
            for intent, patterns in self.rules.items()
        }
    
    def _check_rules(self, message: str) -> List[Tuple[IntentType, float]]:
        """Check message against rule-based patterns"""
        matches = []
        for intent, patterns in self.compiled_rules.items():
            for pattern in patterns:
                if pattern.search(message):
                    # Adjust confidence based on pattern complexity and specificity
                    confidence = 0.8 if len(pattern.pattern) > 20 else 0.6
                    matches.append((intent, confidence))
        return matches
    
    async def _get_ml_classification(self, message: str, context: Dict) -> Tuple[IntentType, float]:
        """Get intent classification from GPT-4"""
        # Use the prompt template from @prompts/intent_classification.txt
        response = await self.openai_client.classify_intent(message, context)
        return self._parse_ml_response(response)
    
    def _parse_ml_response(self, response: str) -> Tuple[IntentType, float]:
        """Parse the ML model's response to get intent and confidence"""
        try:
            # Parse JSON response
            result = json.loads(response)
            
            # Get intent type
            intent_str = result.get("intent", "CASUAL_CHAT")
            try:
                intent = IntentType[intent_str]
            except KeyError:
                intent = IntentType.CASUAL_CHAT
            
            # Get confidence score
            confidence = float(result.get("confidence", 0.0))
            confidence = max(0.0, min(1.0, confidence))  # Clamp between 0 and 1
            
            # Log the classification reasoning
            reasoning = result.get("reasoning", "No reasoning provided")
            logger.info(f"Intent classification: {intent.value} (confidence: {confidence:.2f})")
            logger.info(f"Reasoning: {reasoning}")
            
            return intent, confidence
            
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.error(f"Error parsing intent classification response: {str(e)}")
            return IntentType.CASUAL_CHAT, 0.0
    
    def _combine_classifications(self, 
                              rule_matches: List[Tuple[IntentType, float]], 
                              ml_classification: Tuple[IntentType, float]) -> Tuple[IntentType, float]:
        """Combine rule-based and ML classifications"""
        if not rule_matches:
            return ml_classification
            
        # If we have a high-confidence rule match, prefer it
        best_rule_match = max(rule_matches, key=lambda x: x[1])
        if best_rule_match[1] > 0.8:
            return best_rule_match
            
        # If ML confidence is significantly higher, use it
        if ml_classification[1] > best_rule_match[1] + 0.2:
            return ml_classification
            
        # Default to rule-based match
        return best_rule_match
    
    async def classify(self, message: str, context: Dict = None) -> Tuple[IntentType, float]:
        """Classify message intent using hybrid approach"""
        # Check rule-based patterns
        rule_matches = self._check_rules(message)
        
        # Get ML classification
        ml_classification = await self._get_ml_classification(message, context or {})
        
        # Combine classifications
        return self._combine_classifications(rule_matches, ml_classification) 