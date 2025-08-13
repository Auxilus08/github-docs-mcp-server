"""Configuration management for the GitHub Docs MCP Server."""

import os
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # GitHub API Configuration
    github_token: str = Field(..., description="GitHub personal access token")
    github_api_url: str = Field(default="https://api.github.com", description="GitHub API base URL")
    
    # OpenAI Configuration
    openai_api_key: Optional[str] = Field(default=None, description="OpenAI API key for AI-powered responses")
    openai_model: str = Field(default="gpt-4", description="OpenAI model for generating answers (gpt-4, gpt-3.5-turbo)")
    openai_embedding_model: str = Field(default="text-embedding-ada-002", description="OpenAI embedding model")
    openai_max_tokens: int = Field(default=1500, description="Maximum tokens for OpenAI responses")
    openai_temperature: float = Field(default=0.3, description="Temperature for OpenAI responses")
    
    # Server Configuration
    host: str = Field(default="localhost", description="Server host")
    port: int = Field(default=8000, description="Server port")
    debug: bool = Field(default=False, description="Debug mode")
    log_level: str = Field(default="info", description="Logging level")
    
    # Database Configuration
    database_url: str = Field(default="sqlite+aiosqlite:///./github_docs.db", description="Database URL (SQLite for development, PostgreSQL for production)")
    database_pool_size: int = Field(default=5, description="Database connection pool size")
    database_pool_max_overflow: int = Field(default=10, description="Database connection pool max overflow")
    database_pool_timeout: int = Field(default=30, description="Database connection pool timeout")
    
    # Semantic Search Configuration
    semantic_search_enabled: bool = Field(default=True, description="Enable semantic search features")
    semantic_batch_size: int = Field(default=50, description="Batch size for embedding generation")
    semantic_index_timeout: int = Field(default=300, description="Timeout for repository indexing in seconds")
    
    # MCP Server Configuration
    mcp_server_name: str = Field(default="github-docs-qa", description="MCP server name")
    mcp_server_version: str = Field(default="1.0.0", description="MCP server version")
    
    # Cache Configuration
    cache_ttl_seconds: int = Field(default=3600, description="Cache TTL in seconds")
    max_cache_size: int = Field(default=1000, description="Maximum cache size")
    
    # Hybrid Scoring Configuration
    semantic_model_name: str = Field(default="all-MiniLM-L6-v2", description="Sentence transformer model for semantic similarity")
    tfidf_weight: float = Field(default=0.3, description="Weight for TF-IDF scoring (0.0 to 1.0)")
    semantic_weight: float = Field(default=0.7, description="Weight for semantic similarity (0.0 to 1.0)")
    embedding_cache_dir: str = Field(default=".cache/embeddings", description="Directory for caching embeddings")
    
    # Rate Limiting
    github_api_rate_limit: int = Field(default=5000, description="GitHub API rate limit")
    github_api_rate_period: int = Field(default=3600, description="GitHub API rate limit period")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()
