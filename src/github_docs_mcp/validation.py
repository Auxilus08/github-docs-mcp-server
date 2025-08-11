"""Input validation utilities for the GitHub Docs MCP Server."""

import re
import logging
from typing import Optional, List, Dict, Any, Tuple
from urllib.parse import urlparse

from github_docs_mcp.exceptions import ValidationError

logger = logging.getLogger(__name__)


class RequestValidator:
    """Validates incoming API requests."""
    
    GITHUB_REPO_PATTERN = re.compile(r'^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$')
    GITHUB_OWNER_PATTERN = re.compile(r'^[a-zA-Z0-9._-]+$')
    GITHUB_NAME_PATTERN = re.compile(r'^[a-zA-Z0-9._-]+$')
    
    RESERVED_NAMES = {
        'admin', 'api', 'blog', 'documentation', 'explore', 'features',
        'help', 'issues', 'marketplace', 'notifications', 'organizations',
        'pricing', 'pulls', 'search', 'security', 'settings', 'support',
        'www', 'wiki', 'gist', 'raw', 'status', 'github'
    }
    
    @classmethod
    def validate_repository_format(cls, repository: str) -> Tuple[str, str]:
        """Validate and parse GitHub repository format."""
        if not repository:
            raise ValidationError("Repository cannot be empty", field="repository")
            
        if not isinstance(repository, str):
            raise ValidationError("Repository must be a string", field="repository")
            
        repository = repository.strip()
        
        if '/' not in repository:
            raise ValidationError(
                "Repository must be in format 'owner/repo'", 
                field="repository",
                details={"provided": repository, "expected_format": "owner/repo"}
            )
            
        parts = repository.split('/')
        if len(parts) != 2:
            raise ValidationError(
                "Repository must contain exactly one '/' separator",
                field="repository", 
                details={"provided": repository, "parts_count": len(parts)}
            )
            
        owner, repo = parts
        
        cls._validate_github_name(owner, "owner")
        cls._validate_github_name(repo, "repository name")
        
        if owner.lower() in cls.RESERVED_NAMES:
            raise ValidationError(
                f"'{owner}' is a reserved GitHub name",
                field="repository",
                details={"owner": owner, "reserved": True}
            )
            
        return owner, repo
    
    @classmethod
    def _validate_github_name(cls, name: str, name_type: str) -> None:
        """Validate a GitHub owner or repository name."""
        if not name:
            raise ValidationError(f"{name_type} cannot be empty", field="repository")
            
        if len(name) > 39:  # GitHub limit
            raise ValidationError(
                f"{name_type} cannot be longer than 39 characters",
                field="repository",
                details={"name": name, "length": len(name), "max_length": 39}
            )
            
        # Check for valid characters
        if not cls.GITHUB_NAME_PATTERN.match(name):
            raise ValidationError(
                f"{name_type} can only contain alphanumeric characters, hyphens, underscores, and periods",
                field="repository",
                details={"name": name, "pattern": "^[a-zA-Z0-9._-]+$"}
            )
            
        # Cannot start or end with special characters
        if name.startswith('.') or name.endswith('.'):
            raise ValidationError(
                f"{name_type} cannot start or end with a period",
                field="repository",
                details={"name": name}
            )
            
        if name.startswith('-') or name.endswith('-'):
            raise ValidationError(
                f"{name_type} cannot start or end with a hyphen",
                field="repository", 
                details={"name": name}
            )
    
    @classmethod
    def validate_question(cls, question: str) -> str:
        """
        Validate question input.
        
        Args:
            question: The question string
            
        Returns:
            Cleaned question string
            
        Raises:
            ValidationError: If question is invalid
        """
        if not question:
            raise ValidationError("Question cannot be empty", field="question")
            
        if not isinstance(question, str):
            raise ValidationError("Question must be a string", field="question")
            
        # Clean and validate
        question = question.strip()
        
        if len(question) < 3:
            raise ValidationError(
                "Question must be at least 3 characters long",
                field="question",
                details={"length": len(question), "min_length": 3}
            )
            
        if len(question) > 1000:
            raise ValidationError(
                "Question cannot be longer than 1000 characters",
                field="question",
                details={"length": len(question), "max_length": 1000}
            )
            
        # Check for potentially harmful content
        suspicious_patterns = [
            r'<script[^>]*>',
            r'javascript:',
            r'data:text/html',
            r'vbscript:',
        ]
        
        for pattern in suspicious_patterns:
            if re.search(pattern, question, re.IGNORECASE):
                raise ValidationError(
                    "Question contains potentially harmful content",
                    field="question",
                    details={"reason": "suspicious_pattern_detected"}
                )
                
        return question
    
    @classmethod
    def validate_max_results(cls, max_results: Optional[int]) -> int:
        """
        Validate max_results parameter.
        
        Args:
            max_results: Maximum number of results to return
            
        Returns:
            Validated max_results value
            
        Raises:
            ValidationError: If value is invalid
        """
        if max_results is None:
            return 5  # Default value
            
        if not isinstance(max_results, int):
            raise ValidationError(
                "max_results must be an integer",
                field="max_results",
                details={"provided_type": type(max_results).__name__}
            )
            
        if max_results < 1:
            raise ValidationError(
                "max_results must be at least 1",
                field="max_results",
                details={"provided": max_results, "min_value": 1}
            )
            
        if max_results > 50:
            raise ValidationError(
                "max_results cannot be more than 50",
                field="max_results", 
                details={"provided": max_results, "max_value": 50}
            )
            
        return max_results
    
    @classmethod
    def validate_boolean_flag(cls, value: Optional[bool], field_name: str, default: bool = True) -> bool:
        """
        Validate boolean flags like include_code, include_issues.
        
        Args:
            value: Boolean value to validate
            field_name: Name of the field for error messages
            default: Default value if None
            
        Returns:
            Validated boolean value
            
        Raises:
            ValidationError: If value is invalid
        """
        if value is None:
            return default
            
        if not isinstance(value, bool):
            raise ValidationError(
                f"{field_name} must be a boolean",
                field=field_name,
                details={"provided_type": type(value).__name__}
            )
            
        return value
    
    @classmethod
    def validate_ask_request(cls, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate complete ask request.
        
        Args:
            data: Request data dictionary
            
        Returns:
            Validated and cleaned request data
            
        Raises:
            ValidationError: If any validation fails
        """
        try:
            # Validate required fields
            repository = data.get('repository')
            question = data.get('question')
            
            # Validate repository
            owner, repo = cls.validate_repository_format(repository)
            
            # Validate question
            clean_question = cls.validate_question(question)
            
            # Validate optional fields
            max_results = cls.validate_max_results(data.get('max_results'))
            include_code = cls.validate_boolean_flag(data.get('include_code'), 'include_code', True)
            include_issues = cls.validate_boolean_flag(data.get('include_issues'), 'include_issues', True)
            
            return {
                'repository': f"{owner}/{repo}",
                'owner': owner,
                'repo': repo,
                'question': clean_question,
                'max_results': max_results,
                'include_code': include_code,
                'include_issues': include_issues
            }
            
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Unexpected validation error: {e}")
            raise ValidationError(
                "Invalid request format",
                details={"error": str(e)}
            )
    
    @classmethod
    def validate_repository_path(cls, owner: str, repo: str) -> Tuple[str, str]:
        """
        Validate repository path parameters from URL.
        
        Args:
            owner: Repository owner
            repo: Repository name
            
        Returns:
            Tuple of validated (owner, repo)
            
        Raises:
            ValidationError: If validation fails
        """
        # Validate as individual components
        cls._validate_github_name(owner, "owner")
        cls._validate_github_name(repo, "repository name")
        
        # Check for reserved names
        if owner.lower() in cls.RESERVED_NAMES:
            raise ValidationError(
                f"'{owner}' is a reserved GitHub name",
                field="owner",
                details={"owner": owner, "reserved": True}
            )
            
        return owner, repo


def log_validation_error(error: ValidationError, request_data: Optional[Dict[str, Any]] = None) -> None:
    """Log validation errors with context."""
    logger.warning(
        f"Validation error: {error.message}",
        extra={
            "field": getattr(error, 'field', None),
            "details": error.details,
            "request_data": request_data,
            "error_type": "validation"
        }
    )
