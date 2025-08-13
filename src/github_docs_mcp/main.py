"""Main FastAPI application for the GitHub Docs MCP Server."""

import sys
import os
from pathlib import Path

# Add paths for absolute imports
src_path = Path(__file__).parent.parent
project_root = src_path.parent
sys.path.insert(0, str(src_path))
sys.path.insert(0, str(project_root))

from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exception_handlers import http_exception_handler
import logging
import uvicorn
from datetime import datetime

from github_docs_mcp.config import settings
from github_docs_mcp.mcp_server import MCPServer
from github_docs_mcp.github_client import GitHubClient
from github_docs_mcp.openai_service import OpenAIService
from github_docs_mcp.models import QuestionRequest, QuestionResponse, RepositoryInfo
from github_docs_mcp.exceptions import (
    GitHubDocsMCPException, ValidationError, GitHubAPIError, 
    RepositoryNotFoundError, RateLimitError
)
from github_docs_mcp.validation import RequestValidator, log_validation_error
from github_docs_mcp.error_handler import ErrorHandler, create_error_handler

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="GitHub Docs MCP Server",
    description="A Model Context Protocol server for GitHub repository documentation Q&A",
    version=settings.mcp_server_version,
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add global error handling middleware
app.middleware("http")(create_error_handler)


@app.exception_handler(GitHubDocsMCPException)
async def github_docs_exception_handler(request: Request, exc: GitHubDocsMCPException):
    """Handle custom application exceptions."""
    error_id = ErrorHandler.log_error(exc, request=request)
    error_response = ErrorHandler.create_error_response(exc, request_id=error_id)
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response
    )


@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError):
    """Handle validation errors."""
    log_validation_error(exc)
    error_response = ErrorHandler.create_error_response(exc)
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response
    )


@app.exception_handler(HTTPException)
async def http_exception_handler_override(request: Request, exc: HTTPException):
    """Handle HTTP exceptions with consistent format."""
    error_response = {
        "error": {
            "type": "HTTPException",
            "message": exc.detail,
            "status_code": exc.status_code,
            "timestamp": f"{datetime.utcnow().isoformat()}Z"
        }
    }
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response
    )

# Initialize services
mcp_server = MCPServer()
github_client = GitHubClient()
openai_service = OpenAIService()


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    logger.info("Starting GitHub Docs MCP Server...")
    await mcp_server.initialize()
    await github_client.initialize()
    await openai_service.initialize()
    logger.info("Server initialization complete")


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up on shutdown."""
    logger.info("Shutting down GitHub Docs MCP Server...")
    await mcp_server.cleanup()
    await github_client.cleanup()
    await openai_service.cleanup()
    logger.info("Server shutdown complete")


@app.get("/")
async def root():
    """Root endpoint with server information."""
    return {
        "name": settings.mcp_server_name,
        "version": settings.mcp_server_version,
        "description": "GitHub Documentation Q&A MCP Server",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": "2025-08-11T00:00:00Z"}


@app.get("/status")
async def service_status(request: Request):
    """Get detailed status of all services."""
    try:
        logger.info(f"Status check request from {request.client.host if request.client else 'unknown'}")
        
        status = await mcp_server.get_service_status()
        
        github_status = "healthy" if github_client else "unavailable"
        
        openai_status = "unavailable"
        try:
            if openai_service:
                is_healthy = await openai_service.health_check()
                openai_status = "healthy" if is_healthy else "degraded"
        except Exception as e:
            logger.warning(f"OpenAI health check failed: {e}")
            openai_status = "degraded"
        
        hybrid_scorer_status = "healthy" if hasattr(mcp_server, 'hybrid_scorer') and mcp_server.hybrid_scorer else "unavailable"
        
        enhanced_status = {
            "server": {
                "name": settings.mcp_server_name,
                "version": settings.mcp_server_version,
                "status": "running"
            },
            "services": {
                **status,
                "github_client": github_status,
                "openai_service": openai_status,
                "hybrid_scorer": hybrid_scorer_status
            },
            "features": {
                "ai_powered_answers": openai_status == "healthy",
                "hybrid_relevance_scoring": hybrid_scorer_status == "healthy",
                "github_integration": github_status == "healthy"
            },
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info("Status check completed successfully")
        return enhanced_status
        
    except Exception as e:
        logger.error(f"Error getting service status: {e}")
        return {
            "server": {
                "name": settings.mcp_server_name,
                "version": settings.mcp_server_version,
                "status": "degraded"
            },
            "error": str(e),
            "services": {
                "github_client": "unknown",
                "openai_service": "unknown",
                "hybrid_scorer": "unknown"
            },
            "timestamp": datetime.now().isoformat()
        }


@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: Request, question_request: QuestionRequest):
    """Ask a question about a GitHub repository."""
    start_time = datetime.utcnow()
    
    try:
        logger.info(f"Processing question request from {request.client.host if request.client else 'unknown'}")
        
        validated_data = RequestValidator.validate_ask_request(question_request.dict())
        
        logger.info(f"Processing question: '{validated_data['question'][:100]}...' for repo: {validated_data['repository']}")
        
        response = await mcp_server.process_question(
            repository=validated_data['repository'],
            question=validated_data['question'],
            include_code=validated_data['include_code'],
            include_issues=validated_data['include_issues'],
            max_results=validated_data['max_results']
        )
        
        processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000
        logger.info(f"Successfully processed question in {processing_time:.0f}ms")
        
        return response
        
    except ValidationError as e:
        log_validation_error(e, question_request.dict())
        raise e
    except GitHubAPIError as e:
        logger.error(f"GitHub API error: {e.message}", extra={
            "repository": getattr(question_request, 'repository', 'unknown'),
            "api_status": getattr(e, 'api_status', None)
        })
        raise e
    except Exception as e:
        context = {
            "repository": getattr(question_request, 'repository', 'unknown'),
            "question_length": len(getattr(question_request, 'question', '')),
            "processing_time_ms": (datetime.utcnow() - start_time).total_seconds() * 1000
        }
        error = ErrorHandler.handle_processing_error(e, "question_processing", context)
        logger.error(f"Question processing failed: {error.message}")
        raise error


@app.get("/repository/{owner}/{repo}", response_model=RepositoryInfo)
async def get_repository_info(request: Request, owner: str, repo: str):
    """Get basic information about a GitHub repository."""
    try:
        logger.info(f"Fetching repository info request from {request.client.host if request.client else 'unknown'}")
        
        validated_owner, validated_repo = RequestValidator.validate_repository_path(owner, repo)
        
        logger.info(f"Fetching repository info for {validated_owner}/{validated_repo}")
        
        repo_info = await github_client.get_repository_info(validated_owner, validated_repo)
        
        logger.info(f"Successfully fetched repository info for {validated_owner}/{validated_repo}")
        return repo_info
        
    except ValidationError as e:
        log_validation_error(e, {"owner": owner, "repo": repo})
        raise e
    except GitHubAPIError as e:
        logger.error(f"GitHub API error for {owner}/{repo}: {e.message}")
        raise e
    except Exception as e:
        context = {"repository": f"{owner}/{repo}"}
        error = ErrorHandler.handle_github_api_error(e, context)
        logger.error(f"Repository info fetch failed: {error.message}")
        raise error


@app.post("/search_docs/{repository:path}")
async def search_documents(request: Request, repository: str, query: str, 
                         max_results: int = 10, min_similarity: float = 0.3,
                         document_types: str = None):
    """Search repository documents using semantic similarity."""
    start_time = datetime.utcnow()
    
    try:
        logger.info(f"Semantic search request from {request.client.host if request.client else 'unknown'}")
        
        # Validate repository format
        if "/" not in repository:
            raise ValidationError(f"Invalid repository format: {repository}. Expected 'owner/repo'")
        
        # Parse document types if provided
        doc_types = None
        if document_types:
            doc_types = [t.strip() for t in document_types.split(",") if t.strip()]
        
        # Extract client info for analytics
        client_info = {
            "ip": request.client.host if request.client else None,
            "user_agent": request.headers.get("user-agent")
        }
        
        logger.info(f"Searching documents in {repository} for: '{query[:50]}...'")
        
        results = await mcp_server.search_documents(
            repository=repository,
            query=query,
            max_results=max_results,
            min_similarity=min_similarity,
            document_types=doc_types,
            client_info=client_info
        )
        
        processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000
        logger.info(f"Document search completed in {processing_time:.0f}ms: {len(results)} results")
        
        return {
            "repository": repository,
            "query": query,
            "results": results,
            "total_results": len(results),
            "processing_time_ms": processing_time
        }
        
    except ValidationError as e:
        log_validation_error(e, {"repository": repository, "query": query})
        raise e
    except Exception as e:
        context = {
            "repository": repository,
            "query": query[:100] if query else "empty",
            "processing_time_ms": (datetime.utcnow() - start_time).total_seconds() * 1000
        }
        error = ErrorHandler.handle_processing_error(e, "document_search", context)
        logger.error(f"Document search failed: {error.message}")
        raise error


@app.post("/index/{repository:path}")
async def index_repository(request: Request, repository: str, force_reindex: bool = False):
    """Index a repository for semantic search."""
    start_time = datetime.utcnow()
    
    try:
        logger.info(f"Repository indexing request from {request.client.host if request.client else 'unknown'}")
        
        # Validate repository format
        if "/" not in repository:
            raise ValidationError(f"Invalid repository format: {repository}. Expected 'owner/repo'")
        
        logger.info(f"Indexing repository {repository} (force_reindex={force_reindex})")
        
        result = await mcp_server.index_repository(
            repository=repository,
            force_reindex=force_reindex
        )
        
        processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000
        logger.info(f"Repository indexing completed in {processing_time:.0f}ms")
        
        return result
        
    except ValidationError as e:
        log_validation_error(e, {"repository": repository, "force_reindex": force_reindex})
        raise e
    except Exception as e:
        context = {
            "repository": repository,
            "force_reindex": force_reindex,
            "processing_time_ms": (datetime.utcnow() - start_time).total_seconds() * 1000
        }
        error = ErrorHandler.handle_processing_error(e, "repository_indexing", context)
        logger.error(f"Repository indexing failed: {error.message}")
        raise error


@app.get("/index_status/{repository:path}")
async def get_repository_index_status(request: Request, repository: str):
    """Get indexing status for a repository."""
    try:
        logger.info(f"Index status request from {request.client.host if request.client else 'unknown'}")
        
        # Validate repository format
        if "/" not in repository:
            raise ValidationError(f"Invalid repository format: {repository}. Expected 'owner/repo'")
        
        logger.info(f"Getting index status for {repository}")
        
        status = await mcp_server.get_repository_index_status(repository=repository)
        
        logger.info(f"Successfully retrieved index status for {repository}")
        return status
        
    except ValidationError as e:
        log_validation_error(e, {"repository": repository})
        raise e
    except Exception as e:
        context = {"repository": repository}
        error = ErrorHandler.handle_processing_error(e, "index_status", context)
        logger.error(f"Index status retrieval failed: {error.message}")
        raise error


@app.delete("/index/{repository:path}")
async def delete_repository_index(request: Request, repository: str):
    """Delete all indexed data for a repository."""
    try:
        logger.info(f"Index deletion request from {request.client.host if request.client else 'unknown'}")
        
        # Validate repository format
        if "/" not in repository:
            raise ValidationError(f"Invalid repository format: {repository}. Expected 'owner/repo'")
        
        logger.info(f"Deleting index for {repository}")
        
        result = await mcp_server.delete_repository_index(repository=repository)
        
        logger.info(f"Successfully deleted index for {repository}")
        return {"repository": repository, "deleted": result}
        
    except ValidationError as e:
        log_validation_error(e, {"repository": repository})
        raise e
    except Exception as e:
        context = {"repository": repository}
        error = ErrorHandler.handle_processing_error(e, "index_deletion", context)
        logger.error(f"Index deletion failed: {error.message}")
        raise error


@app.get("/mcp/tools")
async def get_mcp_tools(request: Request):
    """Get available MCP tools and their descriptions."""
    try:
        logger.info(f"MCP tools request from {request.client.host if request.client else 'unknown'}")
        
        tools = await mcp_server.get_available_tools()
        
        logger.info(f"Successfully retrieved {len(tools) if isinstance(tools, list) else 'unknown'} MCP tools")
        return tools
        
    except Exception as e:
        logger.error(f"Error getting MCP tools: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve MCP tools")


@app.post("/mcp/call/{tool_name}")
async def call_mcp_tool(request: Request, tool_name: str, params: dict):
    """Call a specific MCP tool with parameters."""
    try:
        logger.info(f"MCP tool call request from {request.client.host if request.client else 'unknown'}: {tool_name}")
        
        if not tool_name or not tool_name.strip():
            raise ValidationError("Tool name is required")
        
        if not isinstance(params, dict):
            raise ValidationError("Parameters must be a dictionary")
        
        result = await mcp_server.call_tool(tool_name, params)
        
        logger.info(f"Successfully executed MCP tool: {tool_name}")
        return {"result": result, "tool": tool_name}
        
    except ValidationError as e:
        log_validation_error(e, {"tool_name": tool_name, "params": params})
        raise e
    except Exception as e:
        logger.error(f"Error calling MCP tool {tool_name}: {str(e)}")
        if "not found" in str(e).lower() or "unknown tool" in str(e).lower():
            raise HTTPException(status_code=404, detail=f"MCP tool '{tool_name}' not found")
        else:
            raise HTTPException(status_code=500, detail=f"Tool execution error: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(
        "github_docs_mcp.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level
    )


def main():
    """Entry point for console script."""
    import uvicorn
    uvicorn.run(
        "github_docs_mcp.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level
    )
