"""Onboarding configuration and prompts.

This module defines the structure and sequence of the onboarding process.
It separates the configuration (field definitions, sequence) from the actual prompts.
"""

from typing import Dict, Optional, TypedDict, List
import json
import os
from pathlib import Path

class OnboardingField(TypedDict):
    """Type definition for an onboarding field."""
    key: str
    question: str
    why: str
    optional: bool
    is_array: bool

def load_config() -> tuple[Dict[str, OnboardingField], List[str]]:
    """Load onboarding configuration from config.json."""
    try:
        # Get the project root directory (where .env is located)
        root_dir = Path(__file__).parent.parent.parent
        config_path = root_dir / 'config.json'
        
        with open(config_path, 'r') as f:
            config = json.load(f)
            
        return config['onboarding_fields'], config['onboarding_sequence']
    except Exception as e:
        raise RuntimeError(f"Failed to load onboarding configuration: {e}")

# Load configuration from JSON
ONBOARDING_FIELDS, ONBOARDING_SEQUENCE = load_config()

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