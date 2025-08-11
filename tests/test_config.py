"""Test configuration and fixtures for integration tests."""

import pytest
import asyncio
import httpx
import time
from typing import AsyncGenerator

# Test settings
TEST_SERVER_URL = "http://localhost:8000"
TEST_TIMEOUT = 30
MAX_RETRIES = 3
RETRY_DELAY = 2


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
async def server_health_check():
    """Ensure the server is running before tests start."""
    async with httpx.AsyncClient() as client:
        for attempt in range(MAX_RETRIES):
            try:
                response = await client.get(f"{TEST_SERVER_URL}/health", timeout=5)
                if response.status_code == 200:
                    print(f"\n✅ Server is healthy and ready for testing")
                    return True
            except (httpx.RequestError, httpx.TimeoutException) as e:
                if attempt < MAX_RETRIES - 1:
                    print(f"⏳ Server not ready, waiting {RETRY_DELAY}s... (attempt {attempt + 1}/{MAX_RETRIES})")
                    await asyncio.sleep(RETRY_DELAY)
                else:
                    pytest.fail(f"❌ Server is not responding after {MAX_RETRIES} attempts. Please start the server first.")
    
    pytest.fail("Server health check failed")


@pytest.fixture
async def http_client() -> AsyncGenerator[httpx.AsyncClient, None]:
    """Provide an HTTP client for testing."""
    async with httpx.AsyncClient(base_url=TEST_SERVER_URL, timeout=TEST_TIMEOUT) as client:
        yield client


@pytest.fixture
def sample_repository_request():
    """Sample valid repository request data."""
    return {
        "repository": "microsoft/vscode",
        "question": "How do I create a VS Code extension?",
        "include_code": True,
        "include_issues": True,
        "max_results": 5
    }


@pytest.fixture
def invalid_repository_request():
    """Sample invalid repository request data."""
    return {
        "repository": "nonexistent/invalidrepo123",
        "question": "How does this work?",
        "include_code": True,
        "include_issues": True,
        "max_results": 5
    }


class TestHelpers:
    """Helper methods for testing."""
    
    @staticmethod
    def assert_repository_metadata(data: dict, expected_owner: str, expected_name: str):
        """Assert that repository metadata contains expected fields."""
        required_fields = [
            "owner", "name", "full_name", "url", "default_branch",
            "stars_count", "forks_count", "open_issues_count", 
            "has_readme", "has_documentation"
        ]
        
        for field in required_fields:
            assert field in data, f"Missing required field: {field}"
        
        assert data["owner"] == expected_owner
        assert data["name"] == expected_name
        assert data["full_name"] == f"{expected_owner}/{expected_name}"
        assert "github.com" in data["url"]
        assert isinstance(data["stars_count"], int)
        assert isinstance(data["forks_count"], int)
        assert isinstance(data["open_issues_count"], int)
        assert isinstance(data["has_readme"], bool)
        assert isinstance(data["has_documentation"], bool)
    
    @staticmethod
    def assert_ask_response_structure(data: dict):
        """Assert that ask response has correct structure."""
        required_fields = [
            "question", "answer", "repository", "sources", 
            "confidence", "processing_time_ms"
        ]
        
        for field in required_fields:
            assert field in data, f"Missing required field: {field}"
        
        assert isinstance(data["sources"], list)
        assert isinstance(data["confidence"], float)
        assert 0.0 <= data["confidence"] <= 1.0
        assert isinstance(data["processing_time_ms"], int)
        assert data["processing_time_ms"] > 0
        assert len(data["answer"]) > 0
    
    @staticmethod
    def assert_source_structure(source: dict):
        """Assert that a source has correct structure."""
        required_fields = ["type", "url", "path", "relevance_score"]
        
        for field in required_fields:
            assert field in source, f"Missing required field in source: {field}"
        
        assert isinstance(source["relevance_score"], float)
        assert 0.0 <= source["relevance_score"] <= 1.0
        assert "github.com" in source["url"]


# Performance measurement helpers
@pytest.fixture
def performance_timer():
    """Timer fixture for measuring performance."""
    class Timer:
        def __init__(self):
            self.start_time = None
            self.end_time = None
        
        def start(self):
            self.start_time = time.time()
        
        def stop(self):
            self.end_time = time.time()
            return self.elapsed
        
        @property
        def elapsed(self):
            if self.start_time and self.end_time:
                return self.end_time - self.start_time
            return None
    
    return Timer()
