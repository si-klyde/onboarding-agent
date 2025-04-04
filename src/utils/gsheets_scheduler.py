import logging
import asyncio
from datetime import datetime, timedelta
from typing import Optional

from telegram.ext import Application, JobQueue
from sqlalchemy.ext.asyncio import AsyncSession

from ..utils.database import get_async_db
from ..utils.gsheets_exporter import process_exports

# Configure logging
logger = logging.getLogger(__name__)

# Default check interval in seconds (every 3 hours)
DEFAULT_CHECK_INTERVAL = 60 * 60 * 3

async def export_task(context):
    """Scheduled task to export completed, inactive conversations to Google Sheets."""
    logger.info("Running scheduled export task")
    
    try:
        async with get_async_db() as db:
            exported_count = await process_exports(db)
            logger.info(f"Export task completed - {exported_count} sessions exported")
    except Exception as e:
        logger.error(f"Error in export task: {e}", exc_info=True)

def setup_export_scheduler(app: Application, interval_seconds: int = DEFAULT_CHECK_INTERVAL):
    """Set up the scheduler for regular exports of completed conversations."""
    if not app or not app.job_queue:
        logger.error("Cannot set up scheduler - application or job queue not available")
        return False
    
    try:
        # Schedule a recurring job
        job = app.job_queue.run_repeating(
            export_task, 
            interval=interval_seconds,
            first=10  # Start first run 10 seconds after bot startup
        )
        
        logger.info(f"Export scheduler set up with interval: {interval_seconds} seconds")
        return True
        
    except Exception as e:
        logger.error(f"Error setting up export scheduler: {e}", exc_info=True)
        return False

async def run_manual_export() -> int:
    """Run the export process manually, for testing or one-off exports."""
    try:
        async with get_async_db() as db:
            export_count = await process_exports(db)
            return export_count
    except Exception as e:
        logger.error(f"Error in manual export: {e}", exc_info=True)
        return 0

# For testing directly
if __name__ == "__main__":
    import asyncio
    
    async def test_manual_export():
        count = await run_manual_export()
        print(f"Manually exported {count} sessions")
    
    asyncio.run(test_manual_export()) 