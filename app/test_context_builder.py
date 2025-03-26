import logging
from datetime import datetime
from app.utils.context_builder import UnifiedContext, UserContext, MessageContext, OnboardingProgress, FieldValue
from app.database.models import ConversationStatus

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_prompt_structure():
    """Test the structured prompt format"""
    logger.info("🔄 Testing prompt structure...")
    
    # Create test data
    user = UserContext(
        telegram_id="test123",
        name="Test User",
        username="testuser"
    )
    
    # Create onboarding progress with some fields
    onboarding_progress = OnboardingProgress()
    
    # Add a completed single-value field (name)
    onboarding_progress.fields["name"] = FieldValue(
        value="John Doe",
        is_array=False,
        is_complete=True,
        last_updated=datetime.utcnow()
    )
    
    # Add a completed array field (story)
    onboarding_progress.fields["story"] = FieldValue(
        value=[
            "Started coding at 12",
            "Worked at tech companies",
            "Currently focusing on AI"
        ],
        is_array=True,
        is_complete=True,
        last_updated=datetime.utcnow()
    )
    
    # Add some conversation history
    messages = [
        MessageContext(
            message_id=1,
            sender="user",
            content="Hi there!",
            timestamp=datetime.utcnow(),
            order_index=1
        ),
        MessageContext(
            message_id=2,
            sender="bot",
            content="Hello! I'd love to learn more about you. What's your name?",
            timestamp=datetime.utcnow(),
            order_index=2
        ),
        MessageContext(
            message_id=3,
            sender="user",
            content="I'm John Doe",
            timestamp=datetime.utcnow(),
            order_index=3
        )
    ]
    
    # Create unified context
    context = UnifiedContext(
        conversation_id=1,
        state=ConversationStatus.ACTIVE,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
        user=user,
        onboarding_progress=onboarding_progress,
        recent_messages=messages
    )
    
    # Generate and print the prompt
    prompt = context.build_prompt_context()
    logger.info("\n🔍 Generated Prompt Structure:\n")
    logger.info(prompt)

if __name__ == "__main__":
    test_prompt_structure() 