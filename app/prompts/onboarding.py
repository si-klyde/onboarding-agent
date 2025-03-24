"""Onboarding configuration and prompts.

This module defines the structure and sequence of the onboarding process.
It separates the configuration (field definitions, sequence) from the actual prompts.
"""

from typing import Dict, Optional, TypedDict, List

class OnboardingField(TypedDict):
    """Type definition for an onboarding field."""
    key: str
    question: str
    why: str
    optional: bool
    is_array: bool

# Field definitions - pure configuration
ONBOARDING_FIELDS: Dict[str, OnboardingField] = {
    "name": {
        "key": "name",
        "question": "What is your name?",
        "why": "Simple and direct; helps personalize the experience.",
        "optional": False,
        "is_array": False
    },
    
    "story": {
        "key": "story",
        "question": "Share a brief overview of your background or journey. What experiences have brought you here?",
        "why": "Provides context about their personal or professional journey.",
        "optional": False,
        "is_array": True
    },
    
    "current_situation": {
        "key": "current_situation",
        "question": "What is your current role or situation? (For example, your job title, current project, or stage in your journey)",
        "why": "Clarifies their current status and context.",
        "optional": False,
        "is_array": True
    },
    
    "primary_goal": {
        "key": "primary_goal",
        "question": "What is your main objective or goal? What are you aiming to achieve right now?",
        "why": "Identifies their top priority or ambition.",
        "optional": False,
        "is_array": False
    },
    
    "available_resources": {
        "key": "available_resources",
        "question": "What resources or assets do you have available? (For example, skills, network, budget, tools, etc.)",
        "why": "Identifies assets they can leverage.",
        "optional": False,
        "is_array": True
    },
    
    "key_challenges": {
        "key": "key_challenges",
        "question": "What are the main challenges or obstacles you are facing right now?",
        "why": "Identifies areas where support is needed.",
        "optional": False,
        "is_array": True
    },
    
    "how_growgami_help": {
        "key": "how_growgami_help",
        "question": "How do you envision Growgami supporting you in achieving your goals or overcoming challenges?",
        "why": "Identifies their expectations and needs.",
        "optional": False,
        "is_array": True
    },
    
    "telegram_handle": {
        "key": "telegram_handle",
        "question": "If you'd like to stay connected, please share your Telegram username.",
        "why": "Enables continued communication.",
        "optional": True,
        "is_array": False
    }
}

# Define the sequence of fields
ONBOARDING_SEQUENCE: List[str] = [
    "name",
    "story",
    "current_situation",
    "primary_goal",
    "available_resources",
    "key_challenges",
    "how_growgami_help",
    "telegram_handle"
]

def get_field(key: str) -> Optional[OnboardingField]:
    """Get the configuration for a specific field."""
    return ONBOARDING_FIELDS.get(key)

def get_next_field(current_field: Optional[str] = None) -> Optional[str]:
    """Get the next field in the sequence.
    
    Args:
        current_field: The current field key. If None, returns the first field.
        
    Returns:
        The next field key, or None if we're at the end of the sequence.
    """
    if current_field is None:
        return ONBOARDING_SEQUENCE[0]
        
    try:
        current_index = ONBOARDING_SEQUENCE.index(current_field)
        next_index = current_index + 1
        
        if next_index < len(ONBOARDING_SEQUENCE):
            return ONBOARDING_SEQUENCE[next_index]
        return None  # End of sequence
        
    except ValueError:
        return ONBOARDING_SEQUENCE[0]  # Start from beginning if field not found

def get_required_fields() -> List[str]:
    """Get list of required field keys."""
    return [key for key, field in ONBOARDING_FIELDS.items() if not field["optional"]]

def get_array_fields() -> List[str]:
    """Get list of array field keys."""
    return [key for key, field in ONBOARDING_FIELDS.items() if field["is_array"]]

def get_single_fields() -> List[str]:
    """Get list of single value field keys."""
    return [key for key, field in ONBOARDING_FIELDS.items() if not field["is_array"]] 