import logging
from app.database.models import init_db, engine, Base

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def reset_database():
    """Reset the database by dropping and recreating all tables"""
    try:
        logger.info("🔄 Dropping all tables...")
        Base.metadata.drop_all(bind=engine)
        logger.info("✅ All tables dropped")
        
        logger.info("🔄 Creating tables with new schema...")
        Base.metadata.create_all(bind=engine)
        logger.info("✅ All tables created")
        
    except Exception as e:
        logger.error(f"❌ Error resetting database: {str(e)}")
        raise

if __name__ == "__main__":
    reset_database() 