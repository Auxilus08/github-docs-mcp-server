"""Pydantic models for the GitHub Docs MCP Server."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


class QuestionRequest(BaseModel):
    """Request model for asking questions about a repository."""
    
    repository: str = Field(..., description="Repository in format 'owner/repo'")
    question: str = Field(..., description="Natural language question about the repository")
    include_code: bool = Field(default=True, description="Include code samples in the response")
    include_issues: bool = Field(default=True, description="Include relevant issues in the response")
    max_results: int = Field(default=5, description="Maximum number of results to return")


class SourceReference(BaseModel):
    """Reference to a source document or code file."""
    
    type: str = Field(..., description="Type of source (readme, code, issue, discussion)")
    url: str = Field(..., description="URL to the source")
    path: str = Field(..., description="File path in the repository")
    title: Optional[str] = Field(None, description="Title or summary of the source")
    relevance_score: float = Field(..., description="Relevance score (0.0 to 1.0)")


class QuestionResponse(BaseModel):
    """Response model for repository questions."""
    
    question: str = Field(..., description="The original question")
    answer: str = Field(..., description="AI-generated answer to the question")
    repository: str = Field(..., description="Repository that was queried")
    sources: List[SourceReference] = Field(..., description="Sources used to generate the answer")
    confidence: float = Field(..., description="Confidence score of the answer (0.0 to 1.0)")
    processing_time_ms: int = Field(..., description="Time taken to process the question in milliseconds")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Response timestamp")


class RepositoryInfo(BaseModel):
    """Information about a GitHub repository."""
    
    owner: str = Field(..., description="Repository owner")
    name: str = Field(..., description="Repository name")
    full_name: str = Field(..., description="Full repository name (owner/repo)")
    description: Optional[str] = Field(None, description="Repository description")
    url: str = Field(..., description="Repository URL")
    default_branch: str = Field(..., description="Default branch name")
    language: Optional[str] = Field(None, description="Primary programming language")
    topics: List[str] = Field(default_factory=list, description="Repository topics")
    has_readme: bool = Field(..., description="Whether the repository has a README")
    has_documentation: bool = Field(..., description="Whether the repository has documentation")
    documentation_paths: List[str] = Field(default_factory=list, description="Paths to documentation files")
    open_issues_count: int = Field(..., description="Number of open issues")
    stars_count: int = Field(..., description="Number of stars")
    forks_count: int = Field(..., description="Number of forks")
    last_updated: datetime = Field(..., description="Last update timestamp")


class DocumentContent(BaseModel):
    """Content of a documentation file."""
    
    path: str = Field(..., description="File path in the repository")
    content: str = Field(..., description="Raw content of the file")
    content_type: str = Field(..., description="Type of content (markdown, rst, txt, etc.)")
    size: int = Field(..., description="Size of the content in bytes")
    encoding: str = Field(default="utf-8", description="Character encoding")
    last_modified: Optional[datetime] = Field(None, description="Last modification timestamp")


class CodeSnippet(BaseModel):
    """A code snippet with context."""
    
    file_path: str = Field(..., description="Path to the source file")
    content: str = Field(..., description="Code content")
    language: str = Field(..., description="Programming language")
    start_line: int = Field(..., description="Starting line number")
    end_line: int = Field(..., description="Ending line number")
    context: Optional[str] = Field(None, description="Additional context about the code")


class IssueInfo(BaseModel):
    """Information about a GitHub issue."""
    
    number: int = Field(..., description="Issue number")
    title: str = Field(..., description="Issue title")
    body: str = Field(..., description="Issue body content")
    state: str = Field(..., description="Issue state (open/closed)")
    url: str = Field(..., description="Issue URL")
    created_at: datetime = Field(..., description="Creation timestamp")
    updated_at: datetime = Field(..., description="Last update timestamp")
    labels: List[str] = Field(default_factory=list, description="Issue labels")
    author: str = Field(..., description="Issue author username")
    comments_count: int = Field(..., description="Number of comments")


class SearchResult(BaseModel):
    """A search result with relevance scoring."""
    
    content: str = Field(..., description="Matched content")
    source: SourceReference = Field(..., description="Source reference")
    snippet: str = Field(..., description="Relevant snippet from the content")
    relevance_score: float = Field(..., description="Relevance score (0.0 to 1.0)")
    keywords: List[str] = Field(default_factory=list, description="Matched keywords")


class MCPToolDefinition(BaseModel):
    """Definition of an MCP tool."""
    
    name: str = Field(..., description="Tool name")
    description: str = Field(..., description="Tool description")
    parameters: Dict[str, Any] = Field(..., description="Tool parameters schema")
    examples: List[Dict[str, Any]] = Field(default_factory=list, description="Usage examples")
