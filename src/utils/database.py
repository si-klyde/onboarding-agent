from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from contextlib import asynccontextmanager

from ..config import DATABASE_URL, ASYNC_DATABASE_URL
from ..memory.models import Base # Use relative imports

# Synchronous engine (e.g., for migrations or specific sync tasks)
sync_engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=sync_engine)

# Asynchronous engine (preferred for async applications like Telegram bots)
async_engine = create_async_engine(ASYNC_DATABASE_URL, echo=False) # Set echo=True for debugging SQL
AsyncSessionLocal = sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)

def init_db():
    """Initializes the database by creating tables. 
    Use with caution, consider migrations for production.
    """
    # This creates tables based on the synchronous engine.
    # Ensure your models are imported before calling this.
    print("Initializing database...")
    Base.metadata.create_all(bind=sync_engine)
    print("Database initialization complete.")

@asynccontextmanager
async def get_async_db():
    """Provides an async database session via context manager."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise

# Function to get a synchronous session if needed, though async is preferred
def get_db():
    """Provides a synchronous database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

print("Database utilities initialized with async context manager.") 