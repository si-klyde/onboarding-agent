import asyncio
import logging
import sys
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..memory.models import ConversationSession, OnboardingField, Message, ConversationStatus
from ..utils.database import get_async_db
from ..utils.gsheets_exporter import get_session_export_data, export_to_sheets

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

async def find_all_completed_sessions(db: AsyncSession):
    """Find all sessions that are completed regardless of inactivity time."""
    stmt = select(ConversationSession.id).where(
        ConversationSession.status == ConversationStatus.COMPLETED
    )
    
    result = await db.execute(stmt)
    session_ids = [row[0] for row in result.all()]
    
    logger.info(f"Found {len(session_ids)} completed sessions in total")
    return session_ids

async def run_immediate_export():
    """Export all completed sessions immediately for testing."""
    logger.info("Starting immediate export test...")
    
    try:
        async with get_async_db() as db:
            # Find all completed sessions
            session_ids = await find_all_completed_sessions(db)
            
            if not session_ids:
                logger.warning("No completed sessions found - nothing to export")
                return 0
            
            # Get data for each session
            logger.info(f"Getting data for {len(session_ids)} sessions...")
            sessions_data = []
            for session_id in session_ids:
                data = await get_session_export_data(db, session_id)
                if data:
                    sessions_data.append(data)
                    logger.info(f"Prepared data for session {session_id}")
            
            # Export to Google Sheets
            if sessions_data:
                logger.info(f"Exporting {len(sessions_data)} sessions to Google Sheets...")
                success = await export_to_sheets(sessions_data)
                if success:
                    logger.info(f"Successfully exported {len(sessions_data)} sessions")
                    return len(sessions_data)
                else:
                    logger.error("Export to Google Sheets failed")
                    return 0
            else:
                logger.warning("No valid data to export")
                return 0
                
    except Exception as e:
        logger.error(f"Error during immediate export: {e}", exc_info=True)
        return 0

if __name__ == "__main__":
    result = asyncio.run(run_immediate_export())
    print(f"EXPORT RESULT: {result} sessions exported")
    sys.exit(0 if result > 0 else 1) 