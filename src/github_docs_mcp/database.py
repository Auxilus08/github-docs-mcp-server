"""Database connection and setup for semantic search."""

import asyncio
import logging
from typing import Optional, AsyncGenerator
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy import text
from contextlib import asynccontextmanager

from github_docs_mcp.config import settings
from github_docs_mcp.database_models import Base

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages database connections and operations for semantic search."""
    
    def __init__(self):
        self.engine = None
        self.async_session_factory = None
        self.initialized = False
        
    async def initialize(self):
        """Initialize database connection and create tables."""
        try:
            # Create async engine
            database_url = self._get_database_url()
            self.engine = create_async_engine(
                database_url,
                echo=settings.debug,
                pool_size=settings.database_pool_size,
                max_overflow=settings.database_pool_max_overflow,
                pool_pre_ping=True,
                pool_recycle=3600,
                pool_timeout=settings.database_pool_timeout,
            )
            
            # Create session factory
            self.async_session_factory = async_sessionmaker(
                self.engine,
                class_=AsyncSession,
                expire_on_commit=False
            )
            
            # Create tables
            await self._create_tables()
            
            # Mark as initialized before test
            self.initialized = True
            
            # Test connection
            await self._test_connection()
            
            logger.info("Database manager initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise
            
    async def cleanup(self):
        """Clean up database resources."""
        if self.engine:
            await self.engine.dispose()
            self.initialized = False
            logger.info("Database manager cleaned up")
            
    def _get_database_url(self) -> str:
        """Get database URL from settings."""
        return settings.database_url
        
    async def _create_tables(self):
        """Create database tables if they don't exist."""
        try:
            async with self.engine.begin() as conn:
                # Create extension for PostgreSQL if needed (skip for SQLite)
                if "postgresql" in str(self.engine.url):
                    try:
                        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS \"uuid-ossp\""))
                        logger.info("PostgreSQL uuid-ossp extension created/verified")
                    except Exception as e:
                        logger.warning(f"Could not create PostgreSQL extension: {e}")
                
                # Create all tables
                await conn.run_sync(Base.metadata.create_all)
                
            logger.info("Database tables created/verified")
            
        except Exception as e:
            logger.error(f"Failed to create tables: {e}")
            raise
            
    async def _test_connection(self):
        """Test database connection."""
        try:
            async with self.get_session() as session:
                result = await session.execute(text("SELECT 1"))
                assert result.scalar() == 1
                
            logger.info("Database connection test successful")
            
        except Exception as e:
            logger.error(f"Database connection test failed: {e}")
            raise
            
    @asynccontextmanager
    async def get_session(self) -> AsyncGenerator[AsyncSession, None]:
        """Get database session with proper cleanup."""
        if not self.initialized:
            raise RuntimeError("Database manager not initialized")
            
        async with self.async_session_factory() as session:
            try:
                yield session
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()
                
    async def get_session_sync(self) -> AsyncSession:
        """Get a database session (caller is responsible for cleanup)."""
        if not self.initialized:
            raise RuntimeError("Database manager not initialized")
            
        return self.async_session_factory()


# Global database manager instance
db_manager = DatabaseManager()


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Dependency function for FastAPI to get database session."""
    async with db_manager.get_session() as session:
        yield session


async def init_database():
    """Initialize database for the application."""
    await db_manager.initialize()


async def cleanup_database():
    """Cleanup database resources."""
    await db_manager.cleanup()
