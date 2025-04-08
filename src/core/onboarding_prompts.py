from typing import List, Dict, TypedDict

class OnboardingFieldInfo(TypedDict):
    id: str
    prompt: str
    description: str # Why we ask this

# Define the onboarding fields and their prompts based on instructions.md
ONBOARDING_FIELDS: List[OnboardingFieldInfo] = [
    {
        "id": "display_name",
        "prompt": "Cool, what name should I call you?",
        "description": "Helps personalize the experience."
    },
    {
        "id": "user_type",
        "prompt": "Are you reaching out as a potential client looking for services, or as someone interested in working with Growgami?",
        "description": "Identifies if user is a potential client or potential hire."
    },
    {
        "id": "tell_us_your_story",
        "prompt": "Share a brief overview of your background or journey. What experiences have brought you here?",
        "description": "Provides context about personal/professional journey."
    },
    {
        "id": "current_situation",
        "prompt": "What is your current role or situation? (For example, your job title, current project, or stage in your journey)",
        "description": "Clarifies the user's current status."
    },
    {
        "id": "primary_goal",
        "prompt": "What is your main objective or goal? What are you aiming to achieve right now?",
        "description": "Identifies the user's top priority or ambition."
    },
    {
        "id": "available_resources",
        "prompt": "What resources or assets do you have available? (For example, skills, network, budget, tools, etc.)",
        "description": "Encourages sharing of assets they can leverage."
    },
    {
        "id": "key_challenges",
        "prompt": "What are the main challenges or obstacles you are facing right now?",
        "description": "Identifies areas where support is needed."
    },
    {
        "id": "how_can_growgami_help",
        "prompt": "How do you envision Growgami supporting you in achieving your goals or overcoming challenges?",
        "description": "Articulates expectations and needs for tailored support."
    },
    {
        "id": "telegram_handle",
        "prompt": "If you'd like to stay connected, please share your Telegram username. (Optional)",
        "description": "Optional field for continued contact."
    }
]

# Special responses for specific questions
BOT_CREATOR_RESPONSE = "growgamis techteam! specifically a very handsome lad called collide"

# Create a dictionary for easy lookup by id
ONBOARDING_FIELDS_MAP: Dict[str, OnboardingFieldInfo] = {field["id"]: field for field in ONBOARDING_FIELDS}

# Define the order of questions
ONBOARDING_FIELD_ORDER: List[str] = [field["id"] for field in ONBOARDING_FIELDS]

print("Onboarding fields and prompts updated (display_name).") 