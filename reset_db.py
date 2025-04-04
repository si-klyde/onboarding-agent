# reset_db.py
import os
import sys
import psycopg2
from psycopg2 import sql
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from sqlalchemy import create_engine

# --- Path Setup --- 
# Add project root to path to allow importing 'src'
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# --- Imports from src --- 
# Now we can import from src after setting the path
try:
    from src import config
    from src.memory.models import Base # Import Base containing metadata
except ImportError as e:
    print(f"Error: Could not import project modules. Make sure this script is in the project root.")
    print(f"PYTHONPATH: {sys.path}")
    print(f"Details: {e}")
    sys.exit(1)

def reset_database():
    """Drops and recreates the target database and initializes tables."""
    target_db_name = config.POSTGRES_DB
    db_user = config.POSTGRES_USER
    db_password = config.POSTGRES_PASSWORD
    db_host = config.POSTGRES_HOST
    db_port = config.POSTGRES_PORT

    print("--- Database Reset Utility ---")
    print(f"Target Database: {target_db_name}")
    print(f"Host: {db_host}:{db_port}")
    print(f"User: {db_user}")
    print("\nWARNING: This script will permanently delete the database")
    print(f"'{target_db_name}' and all its data, then recreate it.")
    
    confirmation = input("Type 'yes' to confirm and proceed: ")
    if confirmation.lower() != 'yes':
        print("Operation cancelled.")
        return

    conn = None
    try:
        # 1. Connect to default 'postgres' database
        print(f"\nConnecting to default 'postgres' database...")
        conn = psycopg2.connect(
            host=db_host,
            port=db_port,
            user=db_user,
            password=db_password,
            dbname='postgres'
        )
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        print("Connected.")

        with conn.cursor() as cur:
            # 2. Drop the target database (if exists)
            print(f"Attempting to drop database '{target_db_name}' (if it exists)...")
            try:
                # Need to terminate connections before dropping
                cur.execute(sql.SQL("""
                    SELECT pg_terminate_backend(pg_stat_activity.pid)
                    FROM pg_stat_activity
                    WHERE pg_stat_activity.datname = %s
                      AND pid <> pg_backend_pid();
                """), (target_db_name,))
                print(f"Terminated active connections to '{target_db_name}'.")
            except psycopg2.Error as term_err:
                # Might fail if DB doesn't exist or other issues, often safe to ignore
                print(f"Note: Could not terminate connections (may be normal if DB doesn't exist): {term_err}")
            
            try:
                cur.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(target_db_name)))
                print(f"Database '{target_db_name}' dropped successfully (or didn't exist).")
            except psycopg2.Error as drop_err:
                print(f"Error dropping database: {drop_err}")
                print("Please ensure no other processes are connected and the user has permissions.")
                return # Stop if drop fails definitively

            # 3. Create the target database
            print(f"Creating database '{target_db_name}'...")
            try:
                cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db_name)))
                print(f"Database '{target_db_name}' created successfully.")
            except psycopg2.Error as create_err:
                print(f"Error creating database: {create_err}")
                print(f"Ensure user '{db_user}' has CREATEDB privilege.")
                return # Stop if create fails

    except psycopg2.Error as e:
        print(f"\nError connecting to/interacting with PostgreSQL: {e}")
        print("Please check connection details in .env and ensure PostgreSQL server is running.")
        return
    finally:
        if conn:
            conn.close()
            print("Closed connection to 'postgres' database.")

    # 4. Connect to the new target database using SQLAlchemy
    print(f"\nConnecting to new database '{target_db_name}' via SQLAlchemy...")
    try:
        target_db_url = f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{target_db_name}"
        engine = create_engine(target_db_url)
        
        # 5. Create tables
        print("Creating tables based on models...")
        Base.metadata.create_all(engine)
        print("Tables created successfully.")
        print("\n--- Database Reset Complete ---")
        
    except Exception as e:
        print(f"\nError initializing tables in '{target_db_name}': {e}")
        print("Please check model definitions and database connection.")

if __name__ == "__main__":
    reset_database() 