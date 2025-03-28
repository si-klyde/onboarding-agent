import logging
from sqlalchemy.orm import Session
from app.database.models import init_db, get_db, ConversationSession, OnboardingField, User, ConversationStatus
from app.prompts.onboarding import ONBOARDING_FIELDS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_field_storage():
    """Test basic field storage functionality"""
    logger.info("🔄 Starting field storage test...")
    
    # Get database session
    db = next(get_db())
    
    try:
        # Clean up any existing test data first
        existing_user = db.query(User).filter(User.telegram_id == "test123").first()
        if existing_user:
            logger.info("🧹 Cleaning up existing test user...")
            db.delete(existing_user)
            db.commit()
        
        # 1. Create test user
        user = User(
            telegram_id="test123",
            name="Test User"
        )
        db.add(user)
        db.commit()
        logger.info("✅ Created test user")
        
        # 2. Create test session
        session = ConversationSession(
            user_id=user.telegram_id,
            conversation_type="onboarding",
            status=ConversationStatus.ACTIVE
        )
        db.add(session)
        db.commit()
        logger.info("✅ Created test session")
        
        # 3. Test single value field (name)
        name_field = OnboardingField(
            session_id=session.id,
            field_name="name",
            field_value="John Doe",
            source="user",
            confidence_score=1.0
        )
        db.add(name_field)
        db.commit()
        logger.info("✅ Stored name field")
        
        # 4. Test array field (story)
        story_values = [
            "I started coding at age 12",
            "Worked at several tech companies",
            "Currently focusing on AI"
        ]
        for value in story_values:
            story_field = OnboardingField(
                session_id=session.id,
                field_name="story",
                field_value=value,
                source="user",
                confidence_score=1.0
            )
            db.add(story_field)
        db.commit()
        logger.info("✅ Stored story fields")
        
        # 5. Verify stored data
        stored_fields = db.query(OnboardingField).filter(
            OnboardingField.session_id == session.id
        ).all()
        
        # Group fields by name
        field_dict = {}
        for field in stored_fields:
            if field.field_name not in field_dict:
                field_dict[field.field_name] = []
            field_dict[field.field_name].append(field.field_value)
        
        # Print results
        logger.info("\n📝 Stored Fields:")
        for field_name, values in field_dict.items():
            if isinstance(values, list):
                logger.info(f"{field_name}: {', '.join(values)}")
            else:
                logger.info(f"{field_name}: {values}")
        
        # 6. Cleanup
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
    test_field_storage() 