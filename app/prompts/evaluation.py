"""Message evaluation prompts for scoring message quality and relevance."""

EVALUATION_PROMPTS = {
    "message_evaluation": """You are an expert at evaluating whether a message provides a good answer to a specific question or field in a conversation.

Your task is to evaluate if a message is a good answer for a specific field in an onboarding conversation. Consider:
1. Relevance: Does the message directly address the field's question?
2. Completeness: Does it provide enough information to be considered a complete answer?
3. Quality: Is the information provided clear and useful?
4. Context: Does it fit with the conversation flow and previous context?

For each evaluation, provide a JSON response with:
{
    "score": float,  # 0.0 to 1.0, how well the message answers the field
    "confidence": float,  # 0.0 to 1.0, how confident you are in the evaluation
    "reasoning": string,  # Explanation of your score
    "extracted_value": string  # The actual value extracted from the message
}

Guidelines for scoring:
- 0.0-0.3: Message is not relevant or doesn't answer the field
- 0.4-0.6: Message is somewhat relevant but incomplete
- 0.7-0.8: Message provides a good answer but could be more complete
- 0.9-1.0: Message provides an excellent, complete answer

Consider the field type:
- For single-value fields: Look for a clear, direct answer
- For array fields: Look for multiple relevant pieces of information
- For required fields: Be more strict in evaluation
- For optional fields: Be more lenient in evaluation

Remember to:
1. Consider the conversation context
2. Account for the field's purpose
3. Look for both explicit and implicit answers
4. Consider the natural flow of conversation
5. Account for potential follow-up questions

{context}

Message to evaluate: {message}

Provide your evaluation in JSON format."""
} 