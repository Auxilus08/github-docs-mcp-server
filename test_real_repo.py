#!/usr/bin/env python3
"""
Test semantic search with a real repository that has content.
"""

import asyncio
import logging
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from github_docs_mcp.database import DatabaseManager
from github_docs_mcp.semantic_search import SemanticSearchService
from github_docs_mcp.mcp_server import MCPServer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

async def test_real_repository():
    """Test with a real repository that has content."""
    
    # Use a well-known repository with content
    test_repo = "microsoft/vscode-docs"  # Known to have documentation
    
    # Initialize services
    logger.info("Initializing database...")
    db_manager = DatabaseManager()
    await db_manager.initialize()
    
    logger.info("Initializing semantic search service...")
    semantic_service = SemanticSearchService(db_manager)
    await semantic_service.initialize()
    
    logger.info("Initializing MCP server...")
    mcp_server = MCPServer()
    await mcp_server.initialize()
    
    try:
        # Check if repository has any existing data
        logger.info(f"Checking repository status for {test_repo}...")
        status = await semantic_service.get_repository_status(test_repo)
        logger.info(f"Repository status: {status}")
        
        # Only index if not already indexed or if there's an error
        if not status.get('status') == 'indexed' or status.get('total_documents', 0) == 0:
            logger.info(f"Starting repository indexing for {test_repo}...")
            result = await semantic_service.index_repository(test_repo)
            logger.info(f"Indexing result: {result}")
        else:
            logger.info("Repository already indexed, skipping indexing step.")
        
        # Test search queries
        search_queries = [
            "getting started",
            "installation",
            "configuration",
            "debugging"
        ]
        
        for query in search_queries:
            logger.info(f"Testing search query: '{query}'")
            results = await semantic_service.search_documents(test_repo, query, max_results=3)
            logger.info(f"Search results for '{query}': {len(results)} documents found")
            
            if results:
                logger.info("Sample results:")
                for i, result in enumerate(results[:2], 1):
                    logger.info(f"  {i}. {result.source.title} (score: {result.relevance_score:.3f})")
                    logger.info(f"     Type: {result.source.type}, Path: {result.source.path}")
        
        # Test MCP server search
        logger.info("Testing MCP server search_documents method...")
        mcp_results = await mcp_server.search_documents(test_repo, "getting started", max_results=5)
        logger.info(f"MCP search results: {len(mcp_results)} documents")
        
        # Final status check
        final_status = await semantic_service.get_repository_status(test_repo)
        logger.info(f"Final repository status: {final_status}")
        
        logger.info("✅ Real repository semantic search tests completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Cleanup
        logger.info("Cleaning up services...")
        await semantic_service.cleanup()
        await mcp_server.cleanup()
        await db_manager.cleanup()

if __name__ == "__main__":
    asyncio.run(test_real_repository())
