"""Extraction prompts for processing user messages."""

from typing import Dict, List
import json
from pathlib import Path

def load_extraction_rules() -> Dict:
    """Load extraction rules from config.json."""
    try:
        # Get the project root directory (where .env is located)
        root_dir = Path(__file__).parent.parent.parent
        config_path = root_dir / 'config.json'
        
        with open(config_path, 'r') as f:
            config = json.load(f)
            
        return config.get('extraction_rules', {})
    except Exception as e:
        raise RuntimeError(f"Failed to load extraction rules: {e}")

def build_extraction_prompt(fields_to_extract: List[str], context: Dict) -> str:
    """Build the extraction prompt using rules from config."""
    rules = load_extraction_rules()
    
    # Build the base prompt
    prompt = """You are processing a user's message to extract any relevant onboarding information.
    Look for information that matches any of our required fields, even if we weren't explicitly asking for it.
    Return a JSON object with any fields you can confidently extract information for.
    
    Required fields and their extraction rules:
    """
    
    # Add rules for each field
    for field_name in fields_to_extract:
        if field_name in rules:
            field_rules = rules[field_name]
            prompt += f"\n{field_name}:\n"
            prompt += f"- {field_rules['description']}\n"
            for rule in field_rules['rules']:
                prompt += f"- {rule}\n"
            if field_rules.get('examples'):
                prompt += "\nExamples:\n"
                for example in field_rules['examples']:
                    prompt += f"Input: {example['input']}\n"
                    prompt += f"Output: {example['output']}\n"
            prompt += "\n"
    
    # Add final instructions
    prompt += """
    Only include fields where you find relevant information. If you're not confident about a piece of information, don't include that field.
    Format the response as valid JSON with field names as keys."""
    
    return prompt

EXTRACTION_PROMPTS = {
    "onboarding_info": build_extraction_prompt
} 