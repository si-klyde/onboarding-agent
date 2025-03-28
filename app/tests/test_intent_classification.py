import logging
from datetime import datetime
from dotenv import load_dotenv
import os

from app.database.models import get_db, ConversationStatus
from app.database.client import DatabaseClient
from app.openai_client.client import OpenAIClient

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_intent_classification():
    """Test the intent classification system with various message types"""
    try:
        # Initialize components
        session = next(get_db())
        db = DatabaseClient(session)
        openai_client = OpenAIClient(api_key=os.getenv("OPENAI_API_KEY"))

        # Create test user first
        test_user_id = "12345"  # Use existing test user's telegram_id
        user = db.get_or_create_user(
            telegram_id=test_user_id,
            username="test_user",
            name="Test User"
        )
        logger.info(f"✅ Created/retrieved test user: {user.telegram_id}")

        # Test messages for each intent type
        test_cases = [
            # Single Intent Cases
            {
                "message": "My name is Alice Smith",
                "expected_intents": ["ONBOARDING_FIELD_ANSWER"],
                "context": {"current_field": "name"}
            },
            {
                "message": "What do you mean by department?",
                "expected_intents": ["ONBOARDING_FIELD_QUERY"],
                "context": {"current_field": "department"}
            },
            {
                "message": "How's the crypto market today?",
                "expected_intents": ["CASUAL_CHAT"],
                "context": {}
            },
            {
                "message": "What are the company's remote work policies?",
                "expected_intents": ["COMPANY_KNOWLEDGE"],
                "context": {}
            },
            
            # Multiple Intent Cases
            {
                "message": "My email is alice@example.com, and by the way, what's happening with Bitcoin?",
                "expected_intents": ["ONBOARDING_FIELD_ANSWER", "SOCIAL_MEDIA_TRENDING"],
                "context": {"current_field": "email"}
            },
            {
                "message": "I work in Engineering, but could you tell me more about the company culture?",
                "expected_intents": ["ONBOARDING_FIELD_ANSWER", "COMPANY_KNOWLEDGE"],
                "context": {"current_field": "department"}
            },
            {
                "message": "That's not my correct email, it's actually alice.smith@example.com",
                "expected_intents": ["CLARIFICATION_FEEDBACK", "ONBOARDING_FIELD_ANSWER"],
                "context": {"current_field": "email"}
            },
            {
                "message": "I'm interested in DeFi trends. Also, when do I get my company email?",
                "expected_intents": ["SOCIAL_MEDIA_TRENDING", "COMPANY_KNOWLEDGE"],
                "context": {}
            },
            
            # Complex Context Cases
            {
                "message": "Actually, let me correct my department info. I'm in Product, and I'd love to know about the crypto projects we're working on",
                "expected_intents": ["CLARIFICATION_FEEDBACK", "ONBOARDING_FIELD_ANSWER", "CASUAL_CHAT"],
                "context": {
                    "current_field": "department",
                    "previous_answers": {"department": "Engineering"}
                }
            },
            {
                "message": "Before I share my role, can you explain how this information will be used? Also, what's the company's stance on the recent crypto regulations?",
                "expected_intents": ["ONBOARDING_FIELD_QUERY", "COMPANY_KNOWLEDGE", "SOCIAL_MEDIA_TRENDING"],
                "context": {"current_field": "role"}
            }
        ]

        logger.info("🔄 Starting intent classification test...")

        # Create a test session
        session = db.get_or_create_session(test_user_id)
        logger.info(f"✅ Created test session: {session.id}")

        # Test each case
        for i, test_case in enumerate(test_cases, 1):
            logger.info(f"\n📝 Testing case {i}: {test_case['message']}")
            
            # Classify intent
            intent_response = await openai_client.classify_intent(
                message=test_case["message"],
                context=test_case["context"]
            )
            
            # Log results
            logger.info(f"Expected intents: {test_case['expected_intents']}")
            logger.info(f"Classification response: {intent_response}")
            
            # Store message with primary intent and metadata for all intents
            message = db.add_message(
                session_id=session.id,
                sender="user",
                content=test_case["message"],
                intent=intent_response["primary_intent"],
                metadata={
                    "test_case": i,
                    "expected_intents": test_case["expected_intents"],
                    "all_intents": intent_response["all_intents"],
                    "conversation_context": intent_response["conversation_context"],
                    "context": test_case["context"]
                }
            )
            logger.info(f"✅ Stored message with intent: {message.id}")

        # Verify stored messages
        messages = db.get_session_history(session.id)
        logger.info(f"\n📊 Retrieved {len(messages)} messages with intents:")
        for msg in messages:
            # Truncate long messages for display
            display_msg = msg.content[:50] + "..." if len(msg.content) > 50 else msg.content
            logger.info(f"  - {display_msg}")
            logger.info(f"    Primary: {msg.intent}")
            # Safely access all_intents from metadata
            all_intents = []
            if isinstance(msg.message_metadata, dict) and "all_intents" in msg.message_metadata:
                all_intents = [i.get("intent") for i in msg.message_metadata["all_intents"]]
            logger.info(f"    All: {all_intents}")

        logger.info("\n✨ Intent classification test completed!")

    except Exception as e:
        logger.error(f"❌ Error in intent classification test: {str(e)}")
        raise

if __name__ == "__main__":
    import asyncio
    asyncio.run(test_intent_classification()) 