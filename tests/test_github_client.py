"""Test the GitHub client functionality."""

import pytest
from unittest.mock import AsyncMock, patch
from datetime import datetime

from src.github_docs_mcp.github_client import GitHubClient
from src.github_docs_mcp.models import RepositoryInfo, DocumentContent


@pytest.mark.asyncio
async def test_github_client_initialization():
    """Test GitHub client initialization."""
    client = GitHubClient()
    
    # Mock aiohttp session
    with patch('aiohttp.ClientSession') as mock_session:
        await client.initialize()
        mock_session.assert_called_once()
        
    await client.cleanup()


@pytest.mark.asyncio 
async def test_get_repository_info(mock_github_client):
    """Test fetching repository information."""
    # Mock API response
    mock_response = {
        "owner": {"login": "microsoft"},
        "name": "vscode", 
        "full_name": "microsoft/vscode",
        "description": "Visual Studio Code",
        "html_url": "https://github.com/microsoft/vscode",
        "default_branch": "main",
        "language": "TypeScript",
        "topics": ["editor", "vscode"],
        "open_issues_count": 100,
        "stargazers_count": 50000,
        "forks_count": 5000,
        "updated_at": "2025-08-11T00:00:00Z"
    }
    
    # Configure mock
    mock_github_client._make_request.return_value = mock_response
    mock_github_client._find_documentation_paths.return_value = ["README.md", "docs/"]
    mock_github_client._check_file_exists.return_value = True
    
    # Test
    repo_info = await mock_github_client.get_repository_info("microsoft", "vscode")
    
    assert isinstance(repo_info, RepositoryInfo)
    assert repo_info.owner == "microsoft"
    assert repo_info.name == "vscode"
    assert repo_info.has_readme == True
    assert repo_info.has_documentation == True


@pytest.mark.asyncio
async def test_get_file_content(mock_github_client):
    """Test fetching file content."""
    # Mock API response
    import base64
    content = "# Test README\n\nThis is a test."
    encoded_content = base64.b64encode(content.encode()).decode()
    
    mock_response = {
        "type": "file",
        "content": encoded_content,
        "size": len(content)
    }
    
    # Configure mock
    mock_github_client._make_request.return_value = mock_response
    
    # Test
    doc_content = await mock_github_client.get_file_content("microsoft", "vscode", "README.md")
    
    assert isinstance(doc_content, DocumentContent)
    assert doc_content.path == "README.md"
    assert doc_content.content == content
    assert doc_content.content_type == "markdown"


@pytest.mark.asyncio
async def test_content_type_detection():
    """Test content type detection from file extensions."""
    client = GitHubClient()
    
    assert client._get_content_type("README.md") == "markdown"
    assert client._get_content_type("setup.py") == "python"
    assert client._get_content_type("package.json") == "json"
    assert client._get_content_type("config.yaml") == "yaml"
    assert client._get_content_type("unknown.xyz") == "text"


@pytest.mark.asyncio
async def test_language_detection():
    """Test programming language detection."""
    client = GitHubClient()
    
    assert client._detect_language("main.py") == "python"
    assert client._detect_language("app.js") == "javascript"
    assert client._detect_language("Component.tsx") == "typescript"
    assert client._detect_language("README.md") == "markdown"
    assert client._detect_language("unknown.xyz") == "text"
