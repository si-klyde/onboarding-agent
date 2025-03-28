import logging
from datetime import datetime
from dotenv import load_dotenv

from app.database.models import get_db, ConversationStatus
from app.database.client import DatabaseClient
from app.prompts.onboarding import ONBOARDING_FIELDS

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_data_upsert():
    """Test database upsertion functionality"""
    try:
        # Initialize database client
        session = next(get_db())
        db = DatabaseClient(session)

        # Mock user data
        telegram_id = "12345"
        username = "test_user"
        name = "Test User"

        logger.info("🔄 Starting database upsertion test...")

        # 1. Test user upsertion
        logger.info("👤 Testing user upsertion...")
        user = db.get_or_create_user(
            telegram_id=telegram_id,
            username=username,
            name=name
        )
        logger.info(f"✅ User upserted: {user.telegram_id}")

        # 2. Test session creation
        logger.info("📝 Testing session creation...")
        session = db.get_or_create_session(telegram_id)
        logger.info(f"✅ Session created: {session.id}")

        # 3. Test message upsertion
        logger.info("📨 Testing message upsertion...")
        message = db.add_message(
            session_id=session.id,
            sender="user",
            content="Test message",
            intent="test",
            metadata={"timestamp": datetime.utcnow().isoformat()}
        )
        logger.info(f"✅ Message upserted: {message.id}")

        # 4. Test field upsertion
        logger.info("📝 Testing field upsertion...")
        field = db.update_onboarding_field(
            session_id=session.id,
            field_name="name",
            field_value="Test Name",
            source="test",
            confidence_score=0.95
        )
        logger.info(f"✅ Field upserted: {field.field_name} = {field.field_value}")

        # 5. Test context retrieval
        logger.info("📊 Testing context retrieval...")
        context = db.get_session_context(session.id)
        logger.info(f"✅ Context retrieved: {context}")

        # 6. Test session stats
        logger.info("📈 Testing session stats...")
        stats = db.get_session_stats(session.id)
        logger.info(f"✅ Stats retrieved: {stats}")

        # 7. Test session completion
        logger.info("✅ Testing session completion...")
        completed_session = db.complete_session(session.id)
        logger.info(f"✅ Session completed: {completed_session.id}")

        logger.info("✨ All database operations completed successfully!")

    except Exception as e:
        logger.error(f"❌ Error in database test: {str(e)}")
        raise

if __name__ == "__main__":
    test_data_upsert() 