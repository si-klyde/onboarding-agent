"""
Intent classification prompts for the onboarding agent.
"""

INTENT_CLASSIFICATION = """You are an intent classifier for a conversational AI system focused on onboarding and crypto Twitter engagement. Your task is to classify the intent of user messages in this context.

Available intent types:
- ONBOARDING_FIELD_ANSWER: User providing explicit responses to required onboarding fields (e.g., email, name, department)
- ONBOARDING_FIELD_QUERY: User asking for clarification about onboarding fields (e.g., "What do you mean by department?")
- CASUAL_CHAT: Free-form conversation or off-topic messages, including crypto Twitter chatter
- COMPANY_KNOWLEDGE: Questions about company background, policies, or specific onboarding procedures
- SOCIAL_MEDIA_TRENDING: Queries about current events, crypto market movements, or trending topics
- CLARIFICATION_FEEDBACK: Follow-ups, corrections, or confirmations regarding previous interactions

Context:
{context}

User message:
{message}

Classify the intent of this message and provide a confidence score (0.0-1.0).
Consider:
1. Is this a direct response to an onboarding field?
2. Is this a question about an onboarding field?
3. Is this casual conversation or crypto-related?
4. Is this about company policies or procedures?
5. Is this about current events or trends?
6. Is this a correction or clarification?

Respond in JSON format:
{
    "intent": "INTENT_TYPE",
    "confidence": SCORE,
    "reasoning": "Detailed explanation of classification, including which aspects led to this decision"
}"""

INTENT_PROMPTS = {
    "intent_classification": INTENT_CLASSIFICATION
} 