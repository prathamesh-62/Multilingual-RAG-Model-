import os
import sqlite3
from datetime import datetime

# ----- Base Path -----

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FOLDER = os.path.join(BASE_DIR, "sql_db")

os.makedirs(DB_FOLDER, exist_ok=True)

DB_NAME = os.path.join(DB_FOLDER, "database.db")


# =====================================================
# Database Initialization
# =====================================================

def get_connection():
    conn = sqlite3.connect(DB_NAME, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    #----- User Table -----
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT,
        created_at TEXT
    )
    """)

    # ----- Chats Table -----
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chats (
        id TEXT PRIMARY KEY,
        user_id INTEGER,
        output_language TEXT,
        title TEXT,
        created_at TEXT,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """)

    # ----- Messages Table -----
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        chat_id TEXT,
        role TEXT,
        content TEXT,
        timestamp TEXT,
        FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE
        )
    """)

    # # ----- Document Table -----
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        chat_id TEXT,
        doc_name TEXT,
        language TEXT,
        file_hash TEXT,
        uploaded_at TEXT,
        FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE
    )
    """)

    conn.commit()
    conn.close()


# =====================================================
# User Functions
# =====================================================

def create_user(username, password):
    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(
            "INSERT INTO users (username, password, created_at) VALUES (?, ?, ?)",
            (username, password, datetime.utcnow().isoformat())
        )
        conn.commit()
        return True
    except:
        return False
    finally:
        conn.close()


def authenticate_user(username, password):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id FROM users WHERE username=? AND password=?",
        (username, password)
    )

    result = cursor.fetchone()
    conn.close()

    if result:
        return result[0]
    return None


# =====================================================
# Chat Functions
# =====================================================

def create_chat(chat_id, user_id, title="New Chat"):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO chats (id, user_id, title, created_at) VALUES (?, ?, ?, ?)",
        (chat_id, user_id, title, datetime.utcnow().isoformat())
    )

    conn.commit()
    conn.close()


def get_user_chats(user_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id, title FROM chats WHERE user_id=? ORDER BY created_at DESC",
        (user_id,)
    )

    chats = cursor.fetchall()
    conn.close()

    return chats


def rename_chat(chat_id, new_title):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "UPDATE chats SET title=? WHERE id=?",
        (new_title, chat_id)
    )

    conn.commit()
    conn.close()


def delete_chat(chat_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM chats WHERE id=?", (chat_id,))

    conn.commit()
    conn.close()


# =====================================================
# Document Functions
# =====================================================

def create_document(chat_id, doc_name, language, file_hash):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO documents (chat_id, doc_name, language, file_hash, uploaded_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (chat_id, doc_name, language, file_hash, datetime.utcnow().isoformat())
    )

    conn.commit()
    conn.close()


def get_chat_documents(chat_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT doc_name, language FROM documents WHERE chat_id=?",
        (chat_id,)
    )

    docs = cursor.fetchall()
    conn.close()

    return docs

def document_hash_exists(chat_id, file_hash):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id FROM documents
        WHERE chat_id=? AND file_hash=?
        """,
        (chat_id, file_hash)
    )

    result = cursor.fetchone()
    conn.close()

    return result is not None

# =====================================================
# Message Functions
# =====================================================

def save_message(chat_id, role, content):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO messages (chat_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        (chat_id, role, content, datetime.utcnow().isoformat())
    )

    conn.commit()
    conn.close()


def get_chat_messages(chat_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT role, content FROM messages WHERE chat_id=? ORDER BY id ASC",
        (chat_id,)
    )

    messages = cursor.fetchall()
    conn.close()

    return messages


def get_last_assistant_message(chat_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT content FROM messages
        WHERE chat_id=? AND role='assistant'
        ORDER BY id DESC
        LIMIT 1
        """,
        (chat_id,)
    )

    result = cursor.fetchone()
    conn.close()

    return result[0] if result else None

# =====================================================
# Language Functions
# =====================================================

def set_chat_output_language(chat_id, language):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE chats SET output_language=? WHERE id=?",
        (language, chat_id)
    )
    conn.commit()
    conn.close()

def get_chat_output_language(chat_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT output_language FROM chats WHERE id=?",
        (chat_id,)
    )
    result = cursor.fetchone()
    conn.close()
    return result[0] if result else None