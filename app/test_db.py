from app.database.models import create_database, init_db
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_database_creation():
    """Test database and table creation"""
    try:
        # Create database if it doesn't exist
        create_database()
        logger.info("✅ Database creation check completed")
        
        # Initialize tables
        init_db()
        logger.info("✅ Database initialization completed")
        
    except Exception as e:
        logger.error(f"❌ Error during database setup: {str(e)}")
        raise

if __name__ == "__main__":
    test_database_creation() 