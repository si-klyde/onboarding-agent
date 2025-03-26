"""
Intent classification prompts for the onboarding agent.
"""

INTENT_CLASSIFICATION = """You are an intent classifier for a conversational AI system focused on onboarding and crypto Twitter engagement. Your task is to identify ALL relevant intents in user messages, considering both the immediate message and the broader conversation context.

Available intent types:
1. ONBOARDING_FIELD_ANSWER
   - Purpose: Identify explicit responses to required onboarding fields
   - Examples:
     - "My name is John Smith"
     - "My email is john@example.com"
     - "I work in the Engineering department"
   - Key indicators: Direct answers to onboarding questions, personal information

2. ONBOARDING_FIELD_QUERY
   - Purpose: Recognize questions about onboarding fields
   - Examples:
     - "What do you mean by department?"
     - "Could you clarify what you need for the background check?"
     - "Is this field required?"
   - Key indicators: Questions about field meaning, requirements, or process

3. CASUAL_CHAT
   - Purpose: Handle free-form conversation and crypto Twitter chatter
   - Examples:
     - "How's the crypto market today?"
     - "What do you think about the latest NFT trends?"
     - "Just checking in to say hi!"
   - Key indicators: Informal language, crypto-related topics, social chatter

4. COMPANY_KNOWLEDGE
   - Purpose: Capture questions about company policies and procedures
   - Examples:
     - "What are the company's remote work policies?"
     - "How does the onboarding process work?"
     - "What are the benefits?"
   - Key indicators: Questions about company policies, procedures, benefits

5. SOCIAL_MEDIA_TRENDING
   - Purpose: Detect current events and trends requiring real-time insights
   - Examples:
     - "What's happening with Bitcoin right now?"
     - "Any thoughts on the latest crypto regulations?"
     - "What's trending in DeFi?"
   - Key indicators: Current events, market movements, regulatory changes

6. CLARIFICATION_FEEDBACK
   - Purpose: Identify follow-ups, corrections, or confirmations
   - Examples:
     - "That's not what I meant"
     - "Let me correct that"
     - "Is that correct?"
   - Key indicators: Corrections, confirmations, clarifications

Context:
{context}

User message:
{message}

Analyze this message for ALL relevant intents. A single message may have multiple intents with different confidence levels.
Consider:
1. What are the primary and secondary intents in this message?
2. How confident are we about each intent?
3. How does the conversation context influence these intents?
4. Are there any implicit intents based on the context?

Respond in JSON format:
{
    "intents": [
        {
            "intent": "INTENT_TYPE",
            "confidence": SCORE,
            "reasoning": "Explanation of why this intent was detected"
        },
        // Additional intents if present...
    ],
    "conversation_context": {
        "primary_focus": "INTENT_TYPE",
        "requires_structured_response": true/false,
        "context_notes": "Any relevant notes about the conversation state"
    },
    "reasoning": "Overall analysis of the message and its context"
}"""

INTENT_PROMPTS = {
    "intent_classification": INTENT_CLASSIFICATION
} 