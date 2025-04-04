import os
import logging
import json
import datetime
from typing import List, Dict, Any, Optional
from sqlalchemy import select, and_, func
from sqlalchemy.ext.asyncio import AsyncSession
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from ..memory.models import ConversationSession, OnboardingField, Message, ConversationStatus, SenderType, User
from ..core.onboarding_prompts import ONBOARDING_FIELD_ORDER
from .. import config

# Configure logging
logger = logging.getLogger(__name__)

# Load configuration from the centralized config module
SPREADSHEET_ID = config.GOOGLE_SHEETS_SPREADSHEET_ID
CREDENTIALS_FILE = config.GOOGLE_SHEETS_CREDENTIALS_FILE
SHEET_NAME = config.GOOGLE_SHEETS_SHEET_NAME
INACTIVE_HOURS_THRESHOLD = config.INACTIVE_HOURS_THRESHOLD

def get_sheets_service():
    """Set up and return a Google Sheets API service."""
    try:
        credentials = service_account.Credentials.from_service_account_file(
            CREDENTIALS_FILE, 
            scopes=["https://www.googleapis.com/auth/spreadsheets"]
        )
        service = build("sheets", "v4", credentials=credentials)
        return service
    except Exception as e:
        logger.error(f"Failed to set up Google Sheets service: {e}")
        return None

async def find_inactive_completed_sessions(db: AsyncSession) -> List[str]:
    """Find sessions that are completed and have not had activity in the last 6 hours."""
    # Calculate the cutoff time (6 hours ago)
    cutoff_time = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=INACTIVE_HOURS_THRESHOLD)
    
    # First get all completed sessions that haven't been exported yet
    # We need to find the most recent message for each session
    subquery = (
        select(
            Message.session_id,
            func.max(Message.timestamp).label("last_message_time")
        )
        .group_by(Message.session_id)
        .subquery()
    )
    
    # Now join with the sessions table to find completed sessions 
    # with last message older than the cutoff time
    stmt = (
        select(ConversationSession.id)
        .join(
            subquery,
            and_(
                ConversationSession.id == subquery.c.session_id,
                subquery.c.last_message_time < cutoff_time
            )
        )
        .where(ConversationSession.status == ConversationStatus.COMPLETED)
    )
    
    result = await db.execute(stmt)
    session_ids = [row[0] for row in result.all()]
    
    logger.info(f"Found {len(session_ids)} completed sessions inactive for {INACTIVE_HOURS_THRESHOLD}+ hours")
    return session_ids

async def get_session_export_data(db: AsyncSession, session_id: str) -> Dict[str, Any]:
    """Get all data for a session to be exported."""
    try:
        # Get the session 
        stmt = select(ConversationSession).where(ConversationSession.id == session_id)
        result = await db.execute(stmt)
        session = result.scalar_one_or_none()
        
        if not session:
            logger.error(f"Session {session_id} not found")
            return {}
        
        # Get user info separately instead of accessing the relationship
        stmt = select(User).where(User.telegram_id == session.user_id)
        result = await db.execute(stmt)
        user = result.scalar_one_or_none()
        user_name = user.name if user else "Unknown"
        
        # Get all onboarding fields sorted by field_name and updated_at (descending)
        # This allows us to get the most recent value for each field
        stmt = (
            select(OnboardingField)
            .where(OnboardingField.session_id == session_id)
            .order_by(OnboardingField.field_name, OnboardingField.updated_at.desc())
        )
        result = await db.execute(stmt)
        all_fields = result.scalars().all()
        
        # Get the user's telegram handle if available
        user_telegram = None
        for field in all_fields:
            if field.field_name == "telegram_handle":
                user_telegram = field.field_value
                break
        
        # Get the last message timestamp
        stmt = (
            select(Message.timestamp)
            .where(Message.session_id == session_id)
            .order_by(Message.timestamp.desc())
            .limit(1)
        )
        result = await db.execute(stmt)
        last_message_time = result.scalar_one_or_none()
        
        # Get only the most recent value for each field
        field_data = {}
        processed_fields = set()
        
        for field in all_fields:
            # Only process each field_name once (the first occurrence is the most recent due to our sorting)
            if field.field_name not in processed_fields:
                field_data[field.field_name] = field.field_value
                processed_fields.add(field.field_name)
        
        # Create export data
        export_data = {
            "session_id": session_id,
            "user_id": session.user_id,
            "user_name": user_name,
            "user_telegram": user_telegram or "Not provided",
            "conversation_type": session.conversation_type,
            "started_at": session.started_at.isoformat() if session.started_at else None,
            "last_message_at": last_message_time.isoformat() if last_message_time else None,
            "field_data": field_data
        }
        
        logger.info(f"Export data prepared for session {session_id}, fields: {list(field_data.keys())}")
        return export_data
    except Exception as e:
        logger.error(f"Error getting export data for session {session_id}: {e}", exc_info=True)
        return {}

def clean_field_value(value: str) -> str:
    """Clean up field values by removing AI analysis patterns."""
    if not value:
        return ""
        
    # Common AI analysis patterns to remove
    ai_prefixes = [
        "The user ",
        "User ",
        "The candidate "
    ]
    
    # Check if the value starts with any of our AI prefixes
    for prefix in ai_prefixes:
        if value.startswith(prefix):
            # Remove the prefix
            return value[len(prefix):]
    
    # Special handling for different verb patterns
    ai_patterns = [
        " is ", " was ", " has ", " wants ", " envisions ", " needs ", " states ", " mentions "
    ]
    
    for prefix in ai_prefixes:
        for pattern in ai_patterns:
            full_pattern = prefix + pattern
            if value.startswith(full_pattern):
                # Extract the part after the analysis introduction
                return value[len(full_pattern):]
                
    return value

async def export_to_sheets(sessions_data: List[Dict[str, Any]]) -> bool:
    """Export the given sessions data to Google Sheets."""
    if not sessions_data:
        logger.info("No data to export")
        return True
    
    service = get_sheets_service()
    if not service:
        logger.error("Could not initialize Google Sheets service")
        return False
    
    try:
        # First, get current spreadsheet info to get the sheet ID
        sheet_id = None
        try:
            logger.info(f"Getting spreadsheet metadata")
            spreadsheet = service.spreadsheets().get(spreadsheetId=SPREADSHEET_ID).execute()
            # Find the sheet ID for our sheet
            for sheet in spreadsheet.get('sheets', []):
                if sheet['properties']['title'] == SHEET_NAME:
                    sheet_id = sheet['properties']['sheetId'] 
                    logger.info(f"Found sheet ID: {sheet_id} for sheet: {SHEET_NAME}")
                    break
        except Exception as e:
            logger.warning(f"Could not get sheet ID: {e}")
        
        # First, get the current data to find the next row to append
        sheet_range = f"{SHEET_NAME}!A:A"
        logger.info(f"Checking existing data in spreadsheet {SPREADSHEET_ID}, sheet {SHEET_NAME}")
        
        try:
            result = service.spreadsheets().values().get(
                spreadsheetId=SPREADSHEET_ID,
                range=sheet_range
            ).execute()
            logger.info(f"Successfully retrieved sheet data. Found {len(result.get('values', []))} existing rows")
        except Exception as e:
            logger.error(f"Error reading spreadsheet: {e}")
            # Check if the sheet exists, if not, create it
            try:
                logger.info(f"Attempting to get spreadsheet metadata to check if sheet {SHEET_NAME} exists")
                spreadsheet = service.spreadsheets().get(spreadsheetId=SPREADSHEET_ID).execute()
                sheet_exists = any(sheet['properties']['title'] == SHEET_NAME for sheet in spreadsheet['sheets'])
                
                if not sheet_exists:
                    logger.info(f"Sheet {SHEET_NAME} does not exist. Creating it.")
                    request = {
                        'addSheet': {
                            'properties': {
                                'title': SHEET_NAME
                            }
                        }
                    }
                    response = service.spreadsheets().batchUpdate(
                        spreadsheetId=SPREADSHEET_ID,
                        body={'requests': [request]}
                    ).execute()
                    
                    # Get the new sheet ID
                    if 'replies' in response and len(response['replies']) > 0:
                        if 'addSheet' in response['replies'][0]:
                            sheet_id = response['replies'][0]['addSheet']['properties']['sheetId']
                            logger.info(f"Created new sheet with ID: {sheet_id}")
                    
                    result = {'values': []}
                    logger.info(f"Created new sheet: {SHEET_NAME}")
                else:
                    logger.error(f"Sheet {SHEET_NAME} exists but couldn't be read")
                    return False
            except Exception as sheet_error:
                logger.error(f"Error accessing or creating sheet: {sheet_error}")
                return False
        
        # Determine the next row
        next_row = len(result.get('values', [])) + 1
        logger.info(f"Will append data starting at row {next_row}")
        
        # Prepare the headers if the sheet is empty
        if next_row == 1:
            # Simplified headers - only user info and onboarding fields
            headers = [
                "User Name", "Telegram Handle", "Date Completed"
            ]
            
            # Add headers for each onboarding field in the defined order
            for field_id in ONBOARDING_FIELD_ORDER:
                # Make the header more readable by converting snake_case to Title Case
                readable_name = field_id.replace('_', ' ').title()
                headers.append(readable_name)
            
            # Append headers
            logger.info(f"Sheet is empty. Adding headers: {headers}")
            try:
                service.spreadsheets().values().update(
                    spreadsheetId=SPREADSHEET_ID,
                    range=f"{SHEET_NAME}!A1",
                    valueInputOption="RAW",
                    body={"values": [headers]}
                ).execute()
                logger.info("Headers added successfully")
            except Exception as header_error:
                logger.error(f"Error adding headers: {header_error}")
                return False
            
            next_row = 2  # Start data on row 2
        
        # Prepare the data rows
        rows = []
        for session in sessions_data:
            # Format date for better readability
            completed_date = "Unknown"
            if session["last_message_at"]:
                try:
                    dt = datetime.datetime.fromisoformat(session["last_message_at"])
                    completed_date = dt.strftime("%Y-%m-%d")
                except:
                    pass
            
            # Start with simplified user info
            row = [
                session["user_name"],
                session["user_telegram"],
                completed_date
            ]
            
            # Add field data in the proper order, with clean formatting
            for field_id in ONBOARDING_FIELD_ORDER:
                field_value = session["field_data"].get(field_id, "")
                # Clean up the field value using our helper function
                row.append(clean_field_value(field_value))
            
            rows.append(row)
        
        logger.info(f"Prepared {len(rows)} rows of data to append")
        
        # Append the data
        try:
            logger.info(f"Appending data to range {SHEET_NAME}!A{next_row}")
            response = service.spreadsheets().values().append(
                spreadsheetId=SPREADSHEET_ID,
                range=f"{SHEET_NAME}!A{next_row}",
                valueInputOption="RAW",
                insertDataOption="INSERT_ROWS",
                body={"values": rows}
            ).execute()
            
            updated_range = response.get('updates', {}).get('updatedRange', 'Unknown')
            logger.info(f"Data appended successfully to range: {updated_range}")
            
            # Apply formatting to make the sheet more readable
            if sheet_id is not None:
                try:
                    logger.info(f"Applying formatting to sheet ID: {sheet_id}")
                    # Auto-resize columns
                    batch_update_request = {
                        "requests": [
                            {
                                "autoResizeDimensions": {
                                    "dimensions": {
                                        "sheetId": sheet_id,
                                        "dimension": "COLUMNS",
                                        "startIndex": 0,
                                        "endIndex": len(headers) if headers else 10
                                    }
                                }
                            }
                        ]
                    }
                    service.spreadsheets().batchUpdate(
                        spreadsheetId=SPREADSHEET_ID,
                        body=batch_update_request
                    ).execute()
                    logger.info("Formatting applied successfully")
                except Exception as format_error:
                    # Non-critical error, just log it
                    logger.warning(f"Error applying formatting: {format_error}")
            else:
                logger.warning("Skipping formatting - could not determine sheet ID")
            
            return True
        except Exception as append_error:
            logger.error(f"Error appending data: {append_error}")
            return False
        
    except HttpError as error:
        logger.error(f"Google Sheets API error: {error}")
        return False
    except Exception as e:
        logger.error(f"Error exporting to Google Sheets: {e}")
        return False

async def process_exports(db: AsyncSession) -> int:
    """Find and export all eligible completed sessions."""
    # Find sessions to export
    session_ids = await find_inactive_completed_sessions(db)
    
    if not session_ids:
        return 0
    
    # Get data for each session
    sessions_data = []
    for session_id in session_ids:
        data = await get_session_export_data(db, session_id)
        if data:
            sessions_data.append(data)
    
    # Export to Google Sheets
    if sessions_data:
        success = await export_to_sheets(sessions_data)
        if success:
            logger.info(f"Successfully exported {len(sessions_data)} sessions")
            # Return count of exported sessions
            return len(sessions_data)
    
    return 0

# For testing directly
if __name__ == "__main__":
    import asyncio
    from ..utils.database import get_async_db
    
    async def test_export():
        async with get_async_db() as db:
            count = await process_exports(db)
            print(f"Exported {count} sessions")
    
    asyncio.run(test_export()) 