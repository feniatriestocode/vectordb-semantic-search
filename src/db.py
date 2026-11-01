# src/db.py
# This module provides a function to establish a connection
#  to the PostgreSQL database with pgvector support.
import psycopg2
from pgvector.psycopg2 import register_vector

# Connection parameters as defined in docker-compose.yml
DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "vectordb",
    "user": "postgres",
    "password": "password"
}

def get_connection():
    """
    Creates and returns a new Connection object 
    according to the Python DB-API 2.0, with pgvector support.
    """
    conn = psycopg2.connect(**DB_CONFIG)
    conn.rollback()  # Rollback any uncommitted transactions to ensure a clean state
    conn.autocommit = True # We know from theory about transactions, but for this benchmark we want to avoid them with autocommit mode.
                           #This means that each statement is committed immediately after it is executed, without waiting for an explicit commit command.
                           # It is necessary because if some transaction fails, then settings involving the indexes might not be properly applied, and the benchmark will fail.
    register_vector(conn) # Register the vector type in the connection session
    return conn

if __name__ == "__main__":
    # Test the connection
    try:
        conn = get_connection()
        print("Connection to the database established successfully.")
        conn.close()
    except Exception as e:
        print(f"Failed to connect to the database: {e}")