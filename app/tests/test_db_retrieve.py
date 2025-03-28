import logging
from datetime import datetime
from dotenv import load_dotenv

from app.database.models import get_db, ConversationStatus
from app.database.client import DatabaseClient
from app.prompts.onboarding import ONBOARDING_FIELDS

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_data_retrieval():
    """Test database retrieval functionality"""
    try:
        # Initialize database client
        session = next(get_db())
        db = DatabaseClient(session)

        # Test data
        telegram_id = "12345"
        username = "test_user"
        name = "Test User"

        logger.info("🔄 Starting database retrieval test...")

        # 1. Test user retrieval
        logger.info("👤 Testing user retrieval...")
        user = db.get_or_create_user(
            telegram_id=telegram_id,
            username=username,
            name=name
        )
        logger.info(f"✅ User retrieved: {user.telegram_id}")

        # 2. Test session retrieval
        logger.info("📝 Testing session retrieval...")
        session = db.get_or_create_session(telegram_id)
        logger.info(f"✅ Session retrieved: {session.id}")

        # 3. Test active session retrieval
        logger.info("🔍 Testing active session retrieval...")
        active_session = db.get_user_active_session(telegram_id)
        logger.info(f"✅ Active session retrieved: {active_session.id}")

        # 4. Test message history retrieval
        logger.info("📨 Testing message history retrieval...")
        messages = db.get_session_history(session.id)
        logger.info(f"✅ Retrieved {len(messages)} messages")
        for msg in messages[:3]:  # Log first 3 messages
            logger.info(f"  - {msg.sender}: {msg.content[:50]}...")

        # 5. Test session context retrieval
        logger.info("📊 Testing session context retrieval...")
        context = db.get_session_context(session.id)
        logger.info(f"✅ Context retrieved with {len(context.get('recent_messages', []))} messages")
        logger.info(f"✅ Context has {len(context.get('onboarding_fields', {}))} fields")

        # 6. Test session stats retrieval
        logger.info("📈 Testing session stats retrieval...")
        stats = db.get_session_stats(session.id)
        logger.info(f"✅ Stats retrieved: {stats}")

        # 7. Test onboarding completion check
        logger.info("✅ Testing onboarding completion check...")
        is_complete = db.is_onboarding_complete(session.id)
        logger.info(f"✅ Onboarding completion status: {is_complete}")

        # 8. Test field retrieval through context
        logger.info("📝 Testing field retrieval...")
        fields = context.get('onboarding_fields', {})
        for field_name, field_data in fields.items():
            logger.info(f"  - {field_name}: {field_data}")

        # 9. Test message retrieval with intent
        logger.info("🎯 Testing message retrieval with intent...")
        messages_with_intent = [msg for msg in messages if msg.intent]
        logger.info(f"✅ Found {len(messages_with_intent)} messages with intent")

        # 10. Test session metadata retrieval
        logger.info("📋 Testing session metadata retrieval...")
        metadata = session.metadata
        logger.info(f"✅ Session metadata: {metadata}")

        logger.info("✨ All database retrieval operations completed successfully!")

    except Exception as e:
        logger.error(f"❌ Error in database retrieval test: {str(e)}")
        raise

if __name__ == "__main__":
    test_data_retrieval() 