"""Test configuration and fixtures."""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock

from src.github_docs_mcp.config import Settings
from src.github_docs_mcp.github_client import GitHubClient
from src.github_docs_mcp.mcp_server import MCPServer


@pytest.fixture
def test_settings():
    """Test settings with mock values."""
    return Settings(
        github_token="test_token",
        github_api_url="https://api.github.com",
        openai_api_key="test_openai_key",
        host="localhost",
        port=8000,
        debug=True,
        database_url="sqlite+aiosqlite:///:memory:",
        mcp_server_name="test-server",
        mcp_server_version="1.0.0"
    )


@pytest.fixture
def mock_github_client():
    """Mock GitHub client for testing."""
    client = MagicMock(spec=GitHubClient)
    client.initialize = AsyncMock()
    client.cleanup = AsyncMock()
    client.get_repository_info = AsyncMock()
    client.get_file_content = AsyncMock()
    client.get_repository_issues = AsyncMock()
    client.search_code = AsyncMock()
    return client


@pytest.fixture
def mcp_server(mock_github_client):
    """MCP server instance for testing."""
    server = MCPServer()
    server.github_client = mock_github_client
    return server


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()
