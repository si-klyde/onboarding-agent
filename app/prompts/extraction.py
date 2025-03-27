EXTRACTION_PROMPTS = {
    "onboarding_info": """You are processing a user's message to extract any relevant onboarding information.
    Look for information that matches any of our required fields, even if we weren't explicitly asking for it.
    Return a JSON object with any fields you can confidently extract information for.
    
    Required fields and their extraction rules:
    
    1. name:
    - Extract ONLY the actual name (first name and optionally last name) when the user is introducing themselves
    - Remove any extra words or titles
    - If someone provides a nickname or preferred name, use that
    - If unsure about the name, do not include the name field
    - DO NOT extract names from:
      * Bot acknowledgments (e.g., "nice to meet you too Jina")
      * References to other people
      * General mentions of names in conversation
    - Only extract name when it's clear the user is introducing themselves
    
    2. story:
    - Extract information about the user's background, journey, or experiences
    - Look for any mentions of past experiences, education, career history, or life events
    - Include motivations and what led them to their current path
    - Focus on the narrative of their journey, regardless of how it's expressed
    
    3. current_situation:
    - Extract information about their current role, status, or position
    - Look for any descriptions of what they're currently doing
    - Include current projects, studies, work, or life situation
    - Focus on present circumstances, regardless of how they're described
    
    4. primary_goal:
    - Extract their main objective or what they want to achieve
    - Look for any expressions of future aspirations or desired outcomes
    - Include both immediate and long-term goals
    - Focus on what they want to accomplish, regardless of how they express it
    
    5. available_resources:
    - Extract information about skills, tools, or resources they have
    - Look for any mentions of capabilities, knowledge, or assets
    - Include both tangible and intangible resources
    - Focus on what they can bring to their goals
    
    6. key_challenges:
    - Extract information about obstacles or difficulties they're facing
    - Look for any expressions of problems or concerns
    - Include both current and anticipated challenges
    - Focus on what's holding them back or causing difficulty
    
    7. how_growgami_help:
    - Extract information about how they think Growgami can assist them
    - Look for any expressions of needs, requests, or expectations
    - Include both direct and indirect mentions of assistance needed
    - Focus on what kind of support they're looking for
    
    8. telegram_handle:
    - Extract their Telegram username if mentioned
    - Look for any mentions of Telegram or @username format
    - Only include if explicitly provided
    
    Examples of natural language extraction:
    "Hey there! I'm Sarah and I've been working in tech for a while now. Really passionate about helping others learn coding" -> 
    {
        "name": "Sarah",
        "story": "Working in tech",
        "available_resources": "Tech experience",
        "primary_goal": "Help others learn coding"
    }
    
    "Been through a lot in my career, but right now I'm focusing on building my own startup. Finding it tough to get the word out" ->
    {
        "story": "Career experiences",
        "current_situation": "Building startup",
        "key_challenges": "Marketing/getting word out",
        "how_growgami_help": "Help with startup marketing"
    }
    
    "Just trying to figure out my next steps. Have some ideas but need guidance on where to start" ->
    {
        "key_challenges": "Uncertainty about next steps",
        "how_growgami_help": "Need guidance on starting"
    }
    
    Only include fields where you find relevant information. If you're not confident about a piece of information, don't include that field.
    Format the response as valid JSON with field names as keys."""
} 