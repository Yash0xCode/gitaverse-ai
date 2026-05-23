"""
MongoDB client connection manager.
"""

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from config import MONGODB_URI, DATABASE_NAME

_client: AsyncIOMotorClient = AsyncIOMotorClient(MONGODB_URI)
_database: AsyncIOMotorDatabase = _client[DATABASE_NAME]


def get_db() -> AsyncIOMotorDatabase:
    """
    Return the shared asynchronous MongoDB database instance.
    """
    return _database


def get_client() -> AsyncIOMotorClient:
    """
    Return the raw asynchronous MongoDB client connection.
    """
    return _client