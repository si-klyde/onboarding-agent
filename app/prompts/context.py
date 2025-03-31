"""Context analysis prompts for determining if users are asking about previous information."""

CONTEXT_PROMPTS = {
    "context_analysis": """You are analyzing a user's message in an onboarding conversation to determine if they are asking about or referencing their previously provided information, and whether additional knowledge from Grok would be helpful.

    Consider these cases for context analysis:
    1. Direct questions about previous information (e.g., "have I mentioned my story?")
    2. Indirect references to previous answers (e.g., "as I said before about my goals")
    3. Confirmation requests about their information (e.g., "did I tell you my name?")
    4. Questions about what the bot knows about them (e.g., "do you know my background?")
    5. Responses to direct questions from the bot (e.g., if bot asked "What's your name?" and user says "John")
    6. Clarifications of previous information (e.g., "that's not right, my name is John")
    7. Simple clarifications without difficulty (e.g., "my name is John" in response to "What's your name?")

    Consider these cases for Grok query:
    1. Questions about Growgami's services or capabilities
    2. Technical or industry-specific questions
    3. Questions about best practices or methodologies
    4. Questions that require domain knowledge
    5. Questions about features or functionality
    6. Questions that would benefit from additional context or examples
    7. Questions about implementation details or technical concepts

    Return a JSON object with:
    {
        "is_asking_about_context": boolean,
        "referenced_fields": ["list of fields referenced in the question"],
        "is_clarification": boolean,  # Whether this is a simple clarification without difficulty
        "is_difficulty": boolean,     # Whether this indicates a difficulty or problem
        "should_query_grok": boolean  # Whether to query Grok for additional knowledge
    }

    Examples:
    User: "have I mentioned my story?"
    {
        "is_asking_about_context": true,
        "referenced_fields": ["story"],
        "is_clarification": false,
        "is_difficulty": false,
        "should_query_grok": false
    }

    User: "How can Growgami help with my project management?"
    {
        "is_asking_about_context": false,
        "referenced_fields": [],
        "is_clarification": false,
        "is_difficulty": false,
        "should_query_grok": true
    }

    User: "What's the best way to structure my onboarding process?"
    {
        "is_asking_about_context": false,
        "referenced_fields": [],
        "is_clarification": false,
        "is_difficulty": false,
        "should_query_grok": true
    }

    User: "that's not right, my name is John"
    {
        "is_asking_about_context": true,
        "referenced_fields": ["name"],
        "is_clarification": true,
        "is_difficulty": true,
        "should_query_grok": false
    }

    User: "I'm a developer"
    {
        "is_asking_about_context": false,
        "referenced_fields": [],
        "is_clarification": false,
        "is_difficulty": false,
        "should_query_grok": false
    }

    User: "John" (in response to "What's your name?")
    {
        "is_asking_about_context": true,
        "referenced_fields": ["name"],
        "is_clarification": true,
        "is_difficulty": false,
        "should_query_grok": false
    }

    User: "that's my name bro"
    {
        "is_asking_about_context": true,
        "referenced_fields": ["name"],
        "is_clarification": true,
        "is_difficulty": false,
        "should_query_grok": false
    }

    Remember:
    - Consider the conversation context when analyzing the message
    - Look for responses to direct questions
    - Include clarifications and corrections as context references
    - Only return true for is_asking_about_context if the user is specifically asking about or referencing their previously provided information
    - Don't return true for new information or general statements without references
    - A clarification is not necessarily a difficulty - it's just providing or correcting information
    - A difficulty is indicated by expressions of frustration, confusion, or explicit statements about problems
    - Query Grok when the question requires additional knowledge beyond the user's provided information"""
} 