"""Test script for semantic search functionality."""

import asyncio
import logging
import sys
from pathlib import Path

# Add paths for absolute imports
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from github_docs_mcp.database import db_manager
from github_docs_mcp.semantic_search import SemanticSearchService
from github_docs_mcp.mcp_server import MCPServer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


async def test_semantic_search():
    """Test the semantic search functionality."""
    
    # Initialize services
    mcp_server = MCPServer()
    semantic_search = SemanticSearchService()
    
    try:
        logger.info("Initializing database...")
        await db_manager.initialize()
        
        logger.info("Initializing semantic search service...")
        await semantic_search.initialize()
        
        logger.info("Initializing MCP server...")
        await mcp_server.initialize()
        
        # Test repository for indexing (use a small public repo)
        test_repo = "octocat/Hello-World"
        
        logger.info(f"Testing repository indexing for {test_repo}...")
        
        # Check repository status
        status = await semantic_search.get_repository_status(test_repo)
        logger.info(f"Repository status: {status}")
        
        # Index the repository
        logger.info("Starting repository indexing...")
        index_result = await semantic_search.index_repository(test_repo, force_reindex=True)
        logger.info(f"Indexing result: {index_result}")
        
        # Test semantic search
        test_queries = [
            "hello world",
            "getting started",
            "README",
            "documentation"
        ]
        
        for query in test_queries:
            logger.info(f"Testing search query: '{query}'")
            results = await semantic_search.search_documents(
                repository=test_repo,
                query=query,
                max_results=5,
                min_similarity=0.1
            )
            
            logger.info(f"Search results for '{query}': {len(results)} documents found")
            for i, result in enumerate(results):
                logger.info(f"  {i+1}. {result.source.title} (score: {result.relevance_score:.3f})")
        
        # Test MCP server endpoints
        logger.info("Testing MCP server search_documents method...")
        mcp_results = await mcp_server.search_documents(
            repository=test_repo,
            query="hello world example",
            max_results=3
        )
        logger.info(f"MCP search results: {len(mcp_results)} documents")
        
        # Get final status
        final_status = await semantic_search.get_repository_status(test_repo)
        logger.info(f"Final repository status: {final_status}")
        
        logger.info("✅ Semantic search tests completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Test failed with error: {e}")
        raise
    finally:
        # Cleanup
        logger.info("Cleaning up services...")
        await semantic_search.cleanup()
        await mcp_server.cleanup()
        await db_manager.cleanup()


async def test_database_connection():
    """Test database connection and table creation."""
    try:
        logger.info("Testing database connection...")
        await db_manager.initialize()
        
        # Test basic connection
        async with db_manager.get_session() as session:
            from sqlalchemy import text
            result = await session.execute(text("SELECT 1 as test"))
            value = result.scalar()
            logger.info(f"Database connection test: {value}")
        
        logger.info("✅ Database connection test passed!")
        
    except Exception as e:
        logger.error(f"❌ Database connection test failed: {e}")
        raise
    finally:
        await db_manager.cleanup()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test semantic search functionality")
    parser.add_argument("--db-only", action="store_true", help="Test database connection only")
    args = parser.parse_args()
    
    if args.db_only:
        asyncio.run(test_database_connection())
    else:
        asyncio.run(test_semantic_search())
