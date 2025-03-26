import logging
from datetime import datetime
import os
from dotenv import load_dotenv
from sqlalchemy.orm import Session
from app.utils.context_builder import UnifiedContext, UserContext, MessageContext, OnboardingProgress, FieldValue, ContextBuilder
from app.database.models import init_db, get_db, ConversationSession, OnboardingField, User, ConversationStatus, Message
from app.database.client import DatabaseClient
from app.openai_client.client import OpenAIClient
import json
import asyncio

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_context_pipeline():
    """Test the complete context building pipeline with actual database and OpenAI"""
    logger.info("🔄 Starting context pipeline test...")
    
    # Get database session
    db = next(get_db())
    
    try:
        # 1. Clean up any existing test data
        existing_user = db.query(User).filter(User.telegram_id == "test123").first()
        if existing_user:
            logger.info("🧹 Cleaning up existing test user...")
            db.delete(existing_user)
            db.commit()
        
        # 2. Create test user
        user = User(
            telegram_id="test123",
            name="Test User",
            username="testuser"
        )
        db.add(user)
        db.commit()
        logger.info("✅ Created test user")
        
        # 3. Create test session with metadata
        session = ConversationSession(
            user_id=user.telegram_id,
            conversation_type="onboarding",
            status=ConversationStatus.ACTIVE,
            session_metadata={
                "current_field": "story",
                "is_interrupted": False,
                "last_onboarding_field": "name",
                "completion_status": {
                    "name": True,
                    "story": False
                }
            }
        )
        db.add(session)
        db.commit()
        logger.info("✅ Created test session")
        
        # 4. Add some test messages
        messages = [
            Message(
                session_id=session.id,
                sender="user",
                content="Hi there!",
                timestamp=datetime.utcnow(),
                intent="ONBOARDING_FIELD_QUERY"
            ),
            Message(
                session_id=session.id,
                sender="bot",
                content="Hello! I'd love to learn more about you. What's your name?",
                timestamp=datetime.utcnow(),
                intent="ONBOARDING_FIELD_QUERY"
            ),
            Message(
                session_id=session.id,
                sender="user",
                content="I'm John Doe",
                timestamp=datetime.utcnow(),
                intent="ONBOARDING_FIELD_ANSWER"
            )
        ]
        for msg in messages:
            db.add(msg)
        db.commit()
        logger.info("✅ Added test messages")
        
        # 5. Add some onboarding fields
        fields = [
            OnboardingField(
                session_id=session.id,
                field_name="name",
                field_value="John Doe",
                source="user",
                confidence_score=1.0
            ),
            OnboardingField(
                session_id=session.id,
                field_name="story",
                field_value="Started coding at 12",
                source="user",
                confidence_score=1.0
            ),
            OnboardingField(
                session_id=session.id,
                field_name="story",
                field_value="Worked at tech companies",
                source="user",
                confidence_score=1.0
            ),
            OnboardingField(
                session_id=session.id,
                field_name="story",
                field_value="Currently focusing on AI",
                source="user",
                confidence_score=1.0
            )
        ]
        for field in fields:
            db.add(field)
        db.commit()
        logger.info("✅ Added test onboarding fields")
        
        # 6. Initialize context builder and build context
        db_client = DatabaseClient(db)
        context_builder = ContextBuilder(db_client)
        context = await context_builder.build_context(str(session.id))
        
        # 7. Convert to unified context
        unified_context = context_builder.build_context_from_raw(context)
        
        # 8. Generate and print the prompt
        prompt = unified_context.build_prompt_context()
        logger.info("\n🔍 Generated Prompt Structure:\n")
        logger.info(prompt)
        
        # 9. Test OpenAI integration
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set")
            
        openai_client = OpenAIClient(api_key=api_key)
        response = await openai_client.classify_intent(
            "I'm interested in learning more about AI and machine learning",
            unified_context.to_dict()
        )
        
        logger.info("\n🤖 OpenAI Response:")
        logger.info(f"Primary Intent: {response.get('primary_intent', 'Unknown')}")
        if response.get('all_intents'):
            for intent in response['all_intents']:
                logger.info(f"  - {intent.get('intent')}: {intent.get('confidence')} ({intent.get('reasoning')})")
        logger.info(f"Context: {response.get('conversation_context', {})}")
        logger.info(f"Reasoning: {response.get('reasoning', 'No reasoning provided')}")
        
        # 10. Cleanup
        db.delete(session)
        db.delete(user)
        db.commit()
        logger.info("✅ Cleaned up test data")
        
    except Exception as e:
        logger.error(f"❌ Error during test: {str(e)}")
        db.rollback()
        raise
    finally:
        db.close()

if __name__ == "__main__":
    asyncio.run(test_context_pipeline()) 