"""Field-specific extraction rules for onboarding information."""

from typing import Dict, Any, List
from ..prompts.onboarding import get_field

EXTRACTION_RULES = {
    "name": {
        "description": "Extract ONLY the actual name (first and optionally last) when the user is introducing themselves.",
        "rules": [
            "Remove any extra words or titles",
            "If someone provides a nickname or preferred name, use that",
            "If unsure about the name, do not include the name field",
            "DO NOT extract names from:",
            "  * Bot acknowledgments (e.g., 'nice to meet you too Jina')",
            "  * References to other people",
            "  * General mentions of names in conversation",
            "Only extract name when it's clear the user is introducing themselves"
        ],
        "examples": [
            "Input: Hey there! I'm Sarah and I've been working in tech for a while now\nOutput: Sarah",
            "Input: My name is John Smith, but you can call me Johnny\nOutput: Johnny",
            "Input: Nice to meet you too Jina\nOutput: None  # Don't extract from bot acknowledgments"
        ]
    },
    "story": {
        "description": "Extract information about the user's background, journey, or experiences.",
        "rules": [
            "Look for any mentions of past experiences, education, career history, or life events",
            "Include motivations and what led them to their current path",
            "Focus on the narrative of their journey, regardless of how it's expressed",
            "For array fields, each distinct experience or milestone should be a separate entry"
        ],
        "examples": [
            "Input: I've been working in tech for 10 years, started as a developer and now I'm a team lead\nOutput: ['10 years in tech', 'Career progression from developer to team lead']",
            "Input: I studied computer science and then worked at Google for 5 years\nOutput: ['Studied computer science', 'Worked at Google for 5 years']"
        ]
    },
    "current_situation": {
        "description": "Extract information about their current role, status, or position.",
        "rules": [
            "Look for any descriptions of what they're currently doing",
            "Include current projects, studies, work, or life situation",
            "Focus on present circumstances, regardless of how they're described"
        ],
        "examples": [
            "Input: Right now I'm working on a startup project\nOutput: Working on a startup project",
            "Input: I'm currently a student studying AI\nOutput: Student studying AI"
        ]
    },
    "primary_goal": {
        "description": "Extract their main objective or what they want to achieve.",
        "rules": [
            "Look for any expressions of future aspirations or desired outcomes",
            "Include both immediate and long-term goals",
            "Focus on what they want to accomplish, regardless of how they express it"
        ],
        "examples": [
            "Input: I want to build a successful tech company\nOutput: Build a successful tech company",
            "Input: My goal is to learn more about blockchain development\nOutput: Learn blockchain development"
        ]
    },
    "available_resources": {
        "description": "Extract information about skills, tools, or resources they have.",
        "rules": [
            "Look for any mentions of capabilities, knowledge, or assets",
            "Include both tangible and intangible resources",
            "Focus on what they can bring to their goals",
            "For array fields, each distinct resource should be a separate entry"
        ],
        "examples": [
            "Input: I have experience in Python and JavaScript, and I own a powerful computer\nOutput: ['Python programming experience', 'JavaScript programming experience', 'Powerful computer']"
        ]
    },
    "key_challenges": {
        "description": "Extract information about obstacles or difficulties they're facing.",
        "rules": [
            "Look for any expressions of problems or concerns",
            "Include both current and anticipated challenges",
            "Focus on what's holding them back or causing difficulty",
            "For array fields, each distinct challenge should be a separate entry"
        ],
        "examples": [
            "Input: I'm struggling with marketing and finding customers\nOutput: ['Marketing difficulties', 'Customer acquisition challenges']"
        ]
    },
    "how_growgami_help": {
        "description": "Extract information about how they think Growgami can assist them.",
        "rules": [
            "Look for any expressions of needs, requests, or expectations",
            "Include both direct and indirect mentions of assistance needed",
            "Focus on what kind of support they're looking for",
            "For array fields, each distinct need should be a separate entry"
        ],
        "examples": [
            "Input: I need help with marketing and technical guidance\nOutput: ['Marketing assistance', 'Technical guidance']"
        ]
    },
    "telegram_handle": {
        "description": "Extract their Telegram username if mentioned.",
        "rules": [
            "Look for any mentions of Telegram or @username format",
            "Only include if explicitly provided",
            "Remove @ symbol if present"
        ],
        "examples": [
            "Input: My Telegram is @johndoe\nOutput: johndoe",
            "Input: You can reach me at @johndoe on Telegram\nOutput: johndoe"
        ]
    }
}

def build_field_prompt(field_name: str, existing_value: Any = None) -> str:
    """Build a prompt for extracting a specific field."""
    if field_name not in EXTRACTION_RULES:
        return ""
        
    rule = EXTRACTION_RULES[field_name]
    field_config = get_field(field_name)
    
    prompt_parts = [
        f"\nField: {field_name}",
        f"Description: {rule['description']}",
        "Rules:",
        *[f"- {rule}" for rule in rule["rules"]],
        "Examples:",
        *[f"  {example}" for example in rule["examples"]]
    ]
    
    if existing_value:
        prompt_parts.append(f"\nCurrent value: {existing_value}")
        if field_config["is_array"]:
            prompt_parts.append("Note: This is an array field - new values will be added to existing ones")
    
    return "\n".join(prompt_parts)

def build_extraction_prompt(fields_to_extract: List[str], context: Dict[str, Any] = None) -> str:
    """Build a complete extraction prompt based on fields and context."""
    prompt_parts = [
        "You are processing a user's message to extract any relevant onboarding information.",
        "Look for information that matches any of our required fields, even if we weren't explicitly asking for it.",
        "Return a JSON object with any fields you can confidently extract information for.",
        "\nRequired fields and their extraction rules:"
    ]
    
    # Add field-specific prompts
    for field in fields_to_extract:
        existing_value = None
        if context and "onboarding_progress" in context:
            field_data = context["onboarding_progress"].get("fields", {}).get(field)
            if field_data:
                existing_value = field_data.get("value")
        
        field_prompt = build_field_prompt(field, existing_value)
        if field_prompt:
            prompt_parts.append(field_prompt)
    
    # Add conversation history if available
    if context and "recent_messages" in context:
        prompt_parts.extend([
            "\nRecent conversation:",
            *[f"{msg['sender']}: {msg['content']}" 
              for msg in sorted(context["recent_messages"], key=lambda x: x["order_index"])[-3:]]
        ])
    
    prompt_parts.append("\nOnly include fields where you find relevant information. If you're not confident about a piece of information, don't include that field.")
    prompt_parts.append("Format the response as valid JSON with field names as keys.")
    
    return "\n".join(prompt_parts) 