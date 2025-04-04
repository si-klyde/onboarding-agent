import uuid
import logging
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from .models import User, ConversationSession, Message, OnboardingField, SenderType, ConversationStatus

logger = logging.getLogger(__name__)

async def get_or_create_user(db: AsyncSession, telegram_user: dict) -> User:
    """Gets a user by Telegram ID or creates a new one if not found."""
    telegram_id = str(telegram_user.id)
    stmt = select(User).where(User.telegram_id == telegram_id)
    result = await db.execute(stmt)
    user = result.scalar_one_or_none()

    if user:
        # Optionally update name/username if changed
        if user.name != telegram_user.full_name or user.username != telegram_user.username:
            update_stmt = (
                update(User)
                .where(User.telegram_id == telegram_id)
                .values(name=telegram_user.full_name, username=telegram_user.username)
            )
            await db.execute(update_stmt)
            logger.info(f"Updated user info for {telegram_id}")
            # Re-fetch user data if needed, or assume commit handles refresh
            user.name = telegram_user.full_name
            user.username = telegram_user.username
        return user
    else:
        logger.info(f"Creating new user for {telegram_id}")
        new_user = User(
            telegram_id=telegram_id,
            name=telegram_user.full_name,
            username=telegram_user.username
        )
        db.add(new_user)
        # No need to commit here, handled by get_async_db context manager
        # await db.flush() # Flush to get the object state if needed immediately
        # await db.refresh(new_user) # Refresh to get defaults like created_at
        return new_user

async def get_active_session(db: AsyncSession, user_id: str) -> ConversationSession | None:
    """Gets the active conversation session for a given user ID."""
    stmt = select(ConversationSession).where(
        ConversationSession.user_id == user_id,
        ConversationSession.status == ConversationStatus.ACTIVE
    )
    result = await db.execute(stmt)
    session = result.scalar_one_or_none()
    return session

async def get_latest_session(db: AsyncSession, user_id: str) -> ConversationSession | None:
    """Gets the most recent conversation session for a given user ID, regardless of status."""
    stmt = (
        select(ConversationSession)
        .where(ConversationSession.user_id == user_id)
        .order_by(ConversationSession.updated_at.desc())
        .limit(1)
    )
    result = await db.execute(stmt)
    session = result.scalar_one_or_none()
    if session:
        logger.debug(f"Retrieved latest session {session.id} (Status: {session.status}) for user {user_id}")
    else:
        logger.debug(f"No session found for user {user_id}")
    return session

async def create_session(db: AsyncSession, user_id: str) -> ConversationSession:
    """Creates a new conversation session for a user."""
    session_id = str(uuid.uuid4())
    logger.info(f"Creating new session {session_id} for user {user_id}")
    new_session = ConversationSession(
        id=session_id,
        user_id=user_id,
        status=ConversationStatus.ACTIVE # Default is ACTIVE
    )
    db.add(new_session)
    # await db.flush()
    # await db.refresh(new_session)
    return new_session

async def add_message(db: AsyncSession, session_id: str, sender: SenderType, content: str) -> Message:
    """Adds a message to a conversation session."""
    message_id = str(uuid.uuid4())
    logger.info(f"Adding message {message_id} to session {session_id}")
    new_message = Message(
        id=message_id,
        session_id=session_id,
        sender=sender,
        content=content
    )
    db.add(new_message)
    # await db.flush()
    # await db.refresh(new_message)
    return new_message

async def get_onboarding_field(db: AsyncSession, session_id: str, field_name: str) -> OnboardingField | None:
    """Gets a specific onboarding field for a session."""
    stmt = select(OnboardingField).where(
        OnboardingField.session_id == session_id,
        OnboardingField.field_name == field_name
    )
    result = await db.execute(stmt)
    field = result.scalar_one_or_none()
    return field

async def update_onboarding_field(db: AsyncSession, session_id: str, field_name: str, field_value: str) -> OnboardingField:
    """Creates or updates (upserts) an onboarding field for a session."""
    # Attempt to get the existing field first
    existing_field = await get_onboarding_field(db, session_id, field_name)
    
    if existing_field:
        # Field exists, update its value
        logger.info(f"Updating onboarding field '{field_name}' for session {session_id}")
        existing_field.field_value = field_value
        # existing_field.updated_at will be updated automatically by SQLAlchemy's onupdate
        # Ensure the object is added to the session if it wasn't tracked or if state needs merging
        db.add(existing_field)
        # No need to flush or refresh usually, commit handles it.
        return existing_field
    else:
        # Field does not exist, create a new one
        logger.info(f"Creating onboarding field '{field_name}' for session {session_id}")
        field_id = str(uuid.uuid4())
        new_field = OnboardingField(
            id=field_id,
            session_id=session_id,
            field_name=field_name,
            field_value=field_value
        )
        db.add(new_field)
        # No need to flush or refresh, commit handles it.
        return new_field

print("CRUD functions updated (update_onboarding_field fixed).") 