"""Field-specific extraction rules for onboarding information."""

from typing import Dict, Any, List
import json
from pathlib import Path
from ..prompts.onboarding import get_field

def load_config() -> Dict[str, Any]:
    """Load configuration from config.json."""
    try:
        # Get the project root directory (where .env is located)
        root_dir = Path(__file__).parent.parent.parent
        config_path = root_dir / 'config.json'
        
        with open(config_path, 'r') as f:
            config = json.load(f)
            
        return config
    except Exception as e:
        raise RuntimeError(f"Failed to load configuration: {e}")

# Load configuration
CONFIG = load_config()
EXTRACTION_RULES = CONFIG.get('extraction_rules', {})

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
        "IMPORTANT: Only extract information for the fields specified below. Do not create new fields or use field names that aren't in the list.",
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
    
    prompt_parts.extend([
        "\nIMPORTANT RULES:",
        "1. Only include fields from the list above. Do not create new fields.",
        "2. If you're not confident about a piece of information, don't include that field.",
        "3. Format the response as valid JSON with field names as keys.",
        "4. Field names must exactly match those in the list above."
    ])
    
    return "\n".join(prompt_parts) 