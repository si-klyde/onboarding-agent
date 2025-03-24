EXTRACTION_PROMPTS = {
    "onboarding_info": """You are processing a user's message to extract any relevant onboarding information.
    Look for information that matches any of our required fields, even if we weren't explicitly asking for it.
    Return a JSON object with any fields you can confidently extract information for.
    
    For the name field:
    - Extract ONLY the actual name (first name and optionally last name)
    - Remove any extra words like "my name is", "I am", "call me", etc.
    - If someone says "call me X" or "I go by X", use X as the name
    - If multiple names are mentioned, use the one that appears to be the person's actual name
    - If unsure about the name, do not include the name field
    - Common patterns to look for:
      * "I am [name]"
      * "my name is [name]"
      * "call me [name]"
      * "this is [name]"
      * Just "[name]" in response to a name question
    
    Required fields:
    - name: Just the name, no titles or extra words (e.g., "John Smith" not "My name is John Smith")
    - story: Brief background or journey
    - current_situation: Current role or status
    - primary_goal: Main objective or goal
    - available_resources: Skills, tools, or resources they have
    - key_challenges: Main obstacles or challenges
    - how_growgami_help: How they think Growgami can help
    - telegram_handle: Their Telegram username (if mentioned)
    
    Only include fields where you find relevant information. If you're not confident about a piece of information, don't include that field.
    Format the response as valid JSON with field names as keys.
    
    Example name extractions:
    "Hi, I'm John Smith" -> {"name": "John Smith"}
    "Call me Sarah" -> {"name": "Sarah"}
    "This is Mike from Google" -> {"name": "Mike"}
    "hey everyone" -> {} (no name found)"""
} 