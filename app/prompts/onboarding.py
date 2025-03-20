ONBOARDING_PROMPTS = {
    "full_name": {
        "question": "What is your full name?",
        "why": "Simple and direct; helps personalize the experience."
    },
    
    "tell_story": {
        "question": "Share a brief overview of your background or journey. What experiences have brought you here?",
        "why": "Provides a more inviting and descriptive prompt, encouraging users to share context about their personal or professional journey."
    },
    
    "current_situation": {
        "question": "What is your current role or situation? (For example, your job title, current project, or stage in your journey)",
        "why": "Clarifies the user's current status by asking for specific context."
    },
    
    "primary_goal": {
        "question": "What is your main objective or goal? What are you aiming to achieve right now?",
        "why": "Clearly identifies the user's top priority or ambition."
    },
    
    "available_resources": {
        "question": "What resources or assets do you have available? (For example, skills, network, budget, tools, etc.)",
        "why": "Encourages users to consider and share the assets they can leverage."
    },
    
    "key_challenges": {
        "question": "What are the main challenges or obstacles you are facing right now?",
        "why": "Frames the question constructively to help identify areas where support is needed."
    },
    
    "growgami_help": {
        "question": "How do you envision Growgami supporting you in achieving your goals or overcoming challenges?",
        "why": "Invites users to articulate their expectations and needs, making it easier to tailor support or services."
    },
    
    "telegram_handle": {
        "question": "If you'd like to stay connected, please share your Telegram username.",
        "why": "Clearly marked as optional to reduce friction for users preferring other communication channels.",
        "optional": True
    }
}

# Helper function to get next prompt based on current state
def get_next_prompt(current_field=None):
    """
    Returns the next prompt in the onboarding sequence.
    If current_field is None, returns the first prompt.
    """
    sequence = list(ONBOARDING_PROMPTS.keys())
    
    if current_field is None:
        return ONBOARDING_PROMPTS[sequence[0]]
        
    try:
        current_index = sequence.index(current_field)
        next_index = current_index + 1
        
        if next_index < len(sequence):
            return ONBOARDING_PROMPTS[sequence[next_index]]
        return None  # Onboarding complete
        
    except ValueError:
        return ONBOARDING_PROMPTS[sequence[0]]  # Start from beginning if field not found 