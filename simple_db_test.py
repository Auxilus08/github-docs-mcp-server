"""Simple database connection test."""

import asyncio
import logging
import sys
from pathlib import Path

# Add paths for absolute imports
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from github_docs_mcp.config import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


async def test_database():
    """Test database connection without full initialization."""
    try:
        logger.info("Testing database configuration...")
        logger.info(f"Database URL: {settings.database_url}")
        logger.info(f"Pool size: {settings.database_pool_size}")
        logger.info(f"Max overflow: {settings.database_pool_max_overflow}")
        logger.info(f"Timeout: {settings.database_pool_timeout}")
        
        # Try to import and test basic database setup
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy import text
        
        engine = create_async_engine(
            settings.database_url,
            echo=True,
            pool_size=2,
            max_overflow=5,
            pool_pre_ping=True
        )
        
        async with engine.begin() as conn:
            result = await conn.execute(text("SELECT 1 as test"))
            value = result.scalar()
            logger.info(f"Database test query result: {value}")
        
        await engine.dispose()
        logger.info("✅ Database connection test successful!")
        
    except Exception as e:
        logger.error(f"❌ Database connection test failed: {e}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")


if __name__ == "__main__":
    asyncio.run(test_database())
