"""Error handling utilities for the GitHub Docs MCP Server."""

import logging
import traceback
from typing import Dict, Any, Optional, Union
from datetime import datetime

from fastapi import Request, HTTPException
from fastapi.responses import JSONResponse
import aiohttp
import openai

from github_docs_mcp.exceptions import (
    GitHubDocsMCPException, ValidationError, GitHubAPIError, 
    RepositoryNotFoundError, RateLimitError, OpenAIError, 
    ProcessingError, ConfigurationError
)

logger = logging.getLogger(__name__)


class ErrorHandler:
    """Centralized error handling for the application."""
    
    @staticmethod
    def create_error_response(
        error: Union[Exception, str],
        status_code: int = 500,
        request_id: Optional[str] = None,
        include_details: bool = True
    ) -> Dict[str, Any]:
        """
        Create standardized error response.
        
        Args:
            error: Error or error message
            status_code: HTTP status code
            request_id: Optional request ID for tracking
            include_details: Whether to include error details
            
        Returns:
            Error response dictionary
        """
        timestamp = datetime.utcnow().isoformat() + "Z"
        
        if isinstance(error, GitHubDocsMCPException):
            response = {
                "error": {
                    "type": error.__class__.__name__,
                    "message": error.message,
                    "status_code": error.status_code,
                    "timestamp": timestamp
                }
            }
            
            if request_id:
                response["error"]["request_id"] = request_id
                
            if include_details and error.details:
                response["error"]["details"] = error.details
                
        elif isinstance(error, Exception):
            response = {
                "error": {
                    "type": "InternalServerError", 
                    "message": "An internal server error occurred",
                    "status_code": status_code,
                    "timestamp": timestamp
                }
            }
            
            if request_id:
                response["error"]["request_id"] = request_id
                
            if include_details:
                response["error"]["details"] = {
                    "original_error": str(error),
                    "error_type": error.__class__.__name__
                }
        else:
            response = {
                "error": {
                    "type": "GenericError",
                    "message": str(error),
                    "status_code": status_code,
                    "timestamp": timestamp
                }
            }
            
            if request_id:
                response["error"]["request_id"] = request_id
                
        return response
    
    @staticmethod
    def log_error(
        error: Exception,
        context: Optional[Dict[str, Any]] = None,
        request: Optional[Request] = None,
        include_traceback: bool = True
    ) -> str:
        """
        Log error with full context and return error ID.
        
        Args:
            error: Exception to log
            context: Additional context information
            request: FastAPI request object
            include_traceback: Whether to include full stack trace
            
        Returns:
            Error ID for tracking
        """
        error_id = f"err_{int(datetime.utcnow().timestamp() * 1000)}"
        
        # Prepare log context
        log_context = {
            "error_id": error_id,
            "error_type": error.__class__.__name__,
            "error_message": str(error),
        }
        
        # Add request context
        if request:
            log_context.update({
                "method": request.method,
                "url": str(request.url),
                "client_ip": request.client.host if request.client else None,
                "user_agent": request.headers.get("user-agent"),
            })
            
        # Add custom context
        if context:
            log_context["context"] = context
            
        # Add error-specific context
        if isinstance(error, GitHubDocsMCPException):
            log_context["status_code"] = error.status_code
            log_context["details"] = error.details
            
        # Log with appropriate level
        if isinstance(error, (ValidationError, RepositoryNotFoundError)):
            logger.warning(
                f"Client error [{error_id}]: {error}",
                extra=log_context
            )
        elif isinstance(error, RateLimitError):
            logger.warning(
                f"Rate limit error [{error_id}]: {error}",
                extra=log_context
            )
        else:
            logger.error(
                f"Server error [{error_id}]: {error}",
                extra=log_context,
                exc_info=include_traceback
            )
            
        return error_id
    
    @staticmethod
    def handle_github_api_error(error: Exception, context: Optional[Dict[str, Any]] = None) -> GitHubAPIError:
        """
        Convert various GitHub API errors to standardized exceptions.
        
        Args:
            error: Original exception
            context: Additional context
            
        Returns:
            Standardized GitHubAPIError
        """
        context = context or {}
        
        if isinstance(error, aiohttp.ClientResponseError):
            if error.status == 404:
                repo = context.get('repository', 'unknown')
                return RepositoryNotFoundError(repo, details={
                    "status_code": error.status,
                    "github_message": error.message
                })
            elif error.status == 403:
                # Check if it's rate limiting
                if "rate limit" in str(error).lower():
                    return RateLimitError(
                        "GitHub API rate limit exceeded",
                        details={
                            "status_code": error.status,
                            "github_message": error.message
                        }
                    )
                else:
                    return GitHubAPIError(
                        "GitHub API access forbidden - check your token permissions",
                        status_code=403,
                        api_status=error.status,
                        details={
                            "github_message": error.message,
                            "help": "Verify your GitHub token has required permissions"
                        }
                    )
            elif error.status == 401:
                return GitHubAPIError(
                    "GitHub API authentication failed",
                    status_code=401,
                    api_status=error.status,
                    details={
                        "github_message": error.message,
                        "help": "Check your GitHub token configuration"
                    }
                )
            else:
                return GitHubAPIError(
                    f"GitHub API error: {error.message}",
                    status_code=502,
                    api_status=error.status,
                    details={"github_message": error.message}
                )
                
        elif isinstance(error, aiohttp.ClientError):
            return GitHubAPIError(
                "Failed to connect to GitHub API",
                status_code=502,
                details={
                    "error_type": error.__class__.__name__,
                    "message": str(error)
                }
            )
        elif isinstance(error, ValueError):
            # Handle ValueError exceptions from GitHub client
            error_msg = str(error).lower()
            if "resource not found" in error_msg or "not found" in error_msg:
                repo = context.get('repository', 'unknown')
                return RepositoryNotFoundError(repo, details={
                    "message": str(error)
                })
            elif "rate limit" in error_msg or "insufficient permissions" in error_msg:
                return GitHubAPIError(
                    str(error),
                    status_code=403,
                    details={"message": str(error)}
                )
            else:
                return GitHubAPIError(
                    f"GitHub API error: {str(error)}",
                    status_code=500,
                    details={
                        "error_type": error.__class__.__name__,
                        "message": str(error)
                    }
                )
        else:
            return GitHubAPIError(
                f"Unexpected GitHub API error: {str(error)}",
                status_code=500,
                details={
                    "error_type": error.__class__.__name__,
                    "message": str(error)
                }
            )
    
    @staticmethod 
    def handle_openai_error(error: Exception, context: Optional[Dict[str, Any]] = None) -> OpenAIError:
        """
        Convert OpenAI API errors to standardized exceptions.
        
        Args:
            error: Original exception
            context: Additional context
            
        Returns:
            Standardized OpenAIError
        """
        context = context or {}
        
        if hasattr(error, 'status_code'):
            status = error.status_code
            if status == 401:
                return OpenAIError(
                    "OpenAI API authentication failed",
                    status_code=500,
                    api_error_code="authentication_failed",
                    details={
                        "help": "Check your OpenAI API key configuration",
                        "openai_message": str(error)
                    }
                )
            elif status == 429:
                return OpenAIError(
                    "OpenAI API rate limit exceeded",
                    status_code=429,
                    api_error_code="rate_limit_exceeded",
                    details={
                        "help": "Try again later or upgrade your OpenAI plan",
                        "openai_message": str(error)
                    }
                )
            elif status == 400:
                return OpenAIError(
                    "OpenAI API request was invalid",
                    status_code=400,
                    api_error_code="invalid_request",
                    details={"openai_message": str(error)}
                )
            else:
                return OpenAIError(
                    f"OpenAI API error (status {status})",
                    status_code=502,
                    api_error_code=f"api_error_{status}",
                    details={"openai_message": str(error)}
                )
        else:
            return OpenAIError(
                f"OpenAI API error: {str(error)}",
                status_code=500,
                api_error_code="unknown_error",
                details={
                    "error_type": error.__class__.__name__,
                    "message": str(error)
                }
            )
    
    @staticmethod
    def handle_processing_error(error: Exception, component: str, context: Optional[Dict[str, Any]] = None) -> ProcessingError:
        """
        Convert processing errors to standardized exceptions.
        
        Args:
            error: Original exception
            component: Component where error occurred
            context: Additional context
            
        Returns:
            Standardized ProcessingError
        """
        return ProcessingError(
            f"Error in {component}: {str(error)}",
            component=component,
            details={
                "error_type": error.__class__.__name__,
                "message": str(error),
                "context": context or {}
            }
        )


async def create_error_handler(request: Request, call_next):
    """
    Global error handling middleware.
    
    Args:
        request: FastAPI request
        call_next: Next middleware/handler
        
    Returns:
        Response or error response
    """
    try:
        response = await call_next(request)
        return response
    except Exception as error:
        # Log the error
        error_id = ErrorHandler.log_error(error, request=request)
        
        # Handle different error types
        if isinstance(error, GitHubDocsMCPException):
            status_code = error.status_code
        elif isinstance(error, HTTPException):
            status_code = error.status_code
        else:
            status_code = 500
            
        # Create error response
        error_response = ErrorHandler.create_error_response(
            error, 
            status_code=status_code,
            request_id=error_id
        )
        
        return JSONResponse(
            status_code=status_code,
            content=error_response
        )
