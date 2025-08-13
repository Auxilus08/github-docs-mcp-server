"""Database models for semantic search embeddings."""

from sqlalchemy import Column, Integer, String, Text, DateTime, Float, Boolean, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.types import JSON
from sqlalchemy.sql import func
import uuid
from datetime import datetime
from typing import List, Optional

Base = declarative_base()


class DocumentEmbedding(Base):
    """Model for storing document embeddings with metadata."""

    __tablename__ = 'document_embeddings'

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    repository = Column(String(255), nullable=False, index=True)
    document_type = Column(String(50), nullable=False)  # 'readme', 'documentation', 'code', 'issue'
    path = Column(String(512), nullable=False)
    title = Column(String(255), nullable=True)
    content = Column(Text, nullable=False)
    content_hash = Column(String(64), nullable=False, index=True)  # SHA-256 hash of content
    embedding = Column(JSON, nullable=False)  # Use JSON for vector storage
    embedding_model = Column(String(100), nullable=False, default='all-MiniLM-L6-v2')

    # GitHub metadata
    url = Column(String(512), nullable=True)
    file_size = Column(Integer, nullable=True)
    last_modified = Column(DateTime, nullable=True)

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    # Search optimization
    __table_args__ = (
        Index('idx_repo_type', 'repository', 'document_type'),
        Index('idx_repo_path', 'repository', 'path'),
        Index('idx_content_hash', 'content_hash'),
        Index('idx_created_at', 'created_at'),
    )


class RepositoryIndex(Base):
    """Model for tracking repository indexing status."""
    
    __tablename__ = 'repository_indexes'
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    repository = Column(String(255), nullable=False, unique=True, index=True)
    
    # Indexing status
    is_indexed = Column(Boolean, default=False, nullable=False)
    last_indexed_at = Column(DateTime, nullable=True)
    indexing_in_progress = Column(Boolean, default=False, nullable=False)
    
    # Repository metadata
    default_branch = Column(String(100), nullable=True)
    last_commit_sha = Column(String(40), nullable=True)  # Git SHA
    repository_updated_at = Column(DateTime, nullable=True)
    
    # Statistics
    total_documents = Column(Integer, default=0)
    documents_by_type = Column(Text, nullable=True)  # JSON string with counts
    
    # Error tracking
    last_error = Column(Text, nullable=True)
    error_count = Column(Integer, default=0)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class SearchQuery(Base):
    """Model for logging search queries and analytics."""
    
    __tablename__ = 'search_queries'
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    repository = Column(String(255), nullable=False, index=True)
    query_text = Column(Text, nullable=False)
    query_hash = Column(String(64), nullable=False, index=True)  # For deduplication
    
    # Search parameters
    max_results = Column(Integer, default=10)
    min_similarity = Column(Float, default=0.0)
    document_types = Column(String(200), nullable=True)  # Comma-separated
    
    # Results
    results_count = Column(Integer, default=0)
    processing_time_ms = Column(Float, nullable=True)
    
    # Client info
    client_ip = Column(String(45), nullable=True)  # IPv6 support
    user_agent = Column(String(512), nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    
    __table_args__ = (
        Index('idx_query_repo_time', 'repository', 'created_at'),
        Index('idx_query_hash', 'query_hash'),
    )
