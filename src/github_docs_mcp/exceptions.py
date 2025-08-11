"""Custom exceptions for the GitHub Docs MCP Server."""

from typing import Optional, Dict, Any


class GitHubDocsMCPException(Exception):
    """Base exception for GitHub Docs MCP Server."""
    
    def __init__(self, message: str, status_code: int = 500, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details or {}


class ValidationError(GitHubDocsMCPException):
    """Raised when input validation fails."""
    
    def __init__(self, message: str, field: Optional[str] = None, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=422, details=details)
        self.field = field


class GitHubAPIError(GitHubDocsMCPException):
    """Raised when GitHub API calls fail."""
    
    def __init__(self, message: str, status_code: int = 500, api_status: Optional[int] = None, 
                 details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=status_code, details=details)
        self.api_status = api_status


class RepositoryNotFoundError(GitHubAPIError):
    """Raised when a repository is not found or not accessible."""
    
    def __init__(self, repository: str, details: Optional[Dict[str, Any]] = None):
        message = f"Repository '{repository}' not found or not accessible"
        super().__init__(message, status_code=404, api_status=404, details=details)
        self.repository = repository


class RateLimitError(GitHubAPIError):
    """Raised when GitHub API rate limit is exceeded."""
    
    def __init__(self, message: str = "GitHub API rate limit exceeded", 
                 reset_time: Optional[str] = None, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=429, api_status=429, details=details)
        self.reset_time = reset_time


class OpenAIError(GitHubDocsMCPException):
    """Raised when OpenAI API calls fail."""
    
    def __init__(self, message: str, status_code: int = 500, api_error_code: Optional[str] = None,
                 details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=status_code, details=details)
        self.api_error_code = api_error_code


class ProcessingError(GitHubDocsMCPException):
    """Raised when processing fails."""
    
    def __init__(self, message: str, component: Optional[str] = None, 
                 details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=500, details=details)
        self.component = component


class ConfigurationError(GitHubDocsMCPException):
    """Raised when configuration is invalid."""
    
    def __init__(self, message: str, setting: Optional[str] = None,
                 details: Optional[Dict[str, Any]] = None):
        super().__init__(message, status_code=500, details=details)
        self.setting = setting
