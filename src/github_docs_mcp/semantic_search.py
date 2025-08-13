"""Semantic search service with persistent embeddings storage."""

import asyncio
import hashlib
import json
import logging
import numpy as np
import time
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from sentence_transformers import SentenceTransformer
from sqlalchemy import select, update, delete, and_, or_, desc, func
from sqlalchemy.ext.asyncio import AsyncSession

from github_docs_mcp.database import db_manager, DatabaseManager
from github_docs_mcp.database_models import DocumentEmbedding, RepositoryIndex, SearchQuery
from github_docs_mcp.models import SearchResult, SourceReference
from github_docs_mcp.github_client import GitHubClient
from github_docs_mcp.config import settings

logger = logging.getLogger(__name__)


class SemanticSearchService:
    """Service for semantic search with persistent embeddings."""
    
    def __init__(self, db_manager: DatabaseManager, model_name: str = "all-MiniLM-L6-v2"):
        self.db_manager = db_manager
        self.model_name = model_name
        self.model: Optional[SentenceTransformer] = None
        self.github_client: Optional[GitHubClient] = None
        self.initialized = False
        
    async def initialize(self):
        """Initialize the semantic search service."""
        try:
            # Load sentence transformer model
            self.model = SentenceTransformer(self.model_name)
            logger.info(f"Loaded sentence transformer model: {self.model_name}")
            
            # Initialize GitHub client if not provided
            if not self.github_client:
                self.github_client = GitHubClient()
                await self.github_client.initialize()
            
            self.initialized = True
            logger.info("Semantic search service initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize semantic search service: {e}")
            raise
            
    async def cleanup(self):
        """Cleanup resources."""
        if self.github_client:
            await self.github_client.cleanup()
        self.initialized = False
        logger.info("Semantic search service cleaned up")
        
    async def index_repository(self, repository: str, force_reindex: bool = False) -> Dict[str, Any]:
        """Index a repository for semantic search."""
        if not self.initialized:
            raise RuntimeError("Service not initialized")
            
        start_time = time.time()
        
        try:
            async with self.db_manager.get_session() as session:
                # Check if repository is already being indexed
                existing_index = await self._get_repository_index(session, repository)
                
                if existing_index and existing_index.indexing_in_progress and not force_reindex:
                    return {"status": "already_indexing", "repository": repository}
                
                # Mark as indexing in progress
                await self._update_indexing_status(session, repository, in_progress=True)
                
                try:
                    # Get repository info and check for updates
                    owner, repo = repository.split('/', 1)
                    repo_info = await self.github_client.get_repository_info(owner, repo)
                    
                    # Check if we need to reindex
                    needs_reindex = await self._needs_reindex(session, repository, repo_info, force_reindex)
                    
                    if not needs_reindex and not force_reindex:
                        await self._update_indexing_status(session, repository, in_progress=False)
                        return {
                            "status": "up_to_date",
                            "repository": repository,
                            "last_indexed": existing_index.last_indexed_at.isoformat() if existing_index else None
                        }
                    
                    # Clear existing embeddings if reindexing
                    if force_reindex or (existing_index and existing_index.is_indexed):
                        await self._clear_repository_embeddings(session, repository)
                    
                    # Gather all documents
                    documents = await self._gather_repository_documents(owner, repo)
                    
                    # Generate and store embeddings
                    stored_count = await self._store_document_embeddings(session, repository, documents)
                    
                    # Update repository index status
                    await self._update_repository_index(session, repository, repo_info, stored_count)
                    
                    processing_time = (time.time() - start_time) * 1000
                    
                    result = {
                        "status": "completed",
                        "repository": repository,
                        "documents_indexed": stored_count,
                        "processing_time_ms": processing_time,
                        "last_indexed": datetime.utcnow().isoformat()
                    }
                    
                    logger.info(f"Repository {repository} indexed successfully: {stored_count} documents in {processing_time:.0f}ms")
                    return result
                    
                except Exception as e:
                    # Mark indexing as failed
                    await self._update_indexing_status(session, repository, in_progress=False, error=str(e))
                    raise
                    
        except Exception as e:
            logger.error(f"Failed to index repository {repository}: {e}")
            raise
            
    async def search_documents(self, 
                             repository: str,
                             query: str,
                             max_results: int = 10,
                             min_similarity: float = 0.0,
                             document_types: Optional[List[str]] = None,
                             client_info: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """Search documents using semantic similarity."""
        if not self.initialized:
            raise RuntimeError("Service not initialized")
            
        start_time = time.time()
        
        try:
            # Generate query embedding
            query_embedding = self.model.encode([query])[0].tolist()
            
            async with self.db_manager.get_session() as session:
                # Check if repository is indexed
                repo_index = await self._get_repository_index(session, repository)
                if not repo_index or not repo_index.is_indexed:
                    # Try to index the repository
                    await self.index_repository(repository)
                
                # Build search query
                search_query = select(DocumentEmbedding).where(
                    DocumentEmbedding.repository == repository
                )
                
                if document_types:
                    search_query = search_query.where(
                        DocumentEmbedding.document_type.in_(document_types)
                    )
                
                # Execute search query
                result = await session.execute(search_query)
                embeddings = result.scalars().all()
                
                if not embeddings:
                    return []
                
                # Calculate similarities
                similarities = []
                for emb in embeddings:
                    similarity = self._cosine_similarity(query_embedding, emb.embedding)
                    if similarity >= min_similarity:
                        similarities.append((emb, similarity))
                
                # Sort by similarity and limit results
                similarities.sort(key=lambda x: x[1], reverse=True)
                similarities = similarities[:max_results]
                
                # Convert to SearchResult objects
                results = []
                for emb, similarity in similarities:
                    source = SourceReference(
                        type=emb.document_type,
                        url=emb.url or "",
                        path=emb.path,
                        title=emb.title or emb.path,
                        relevance_score=similarity
                    )
                    
                    # Generate snippet from content (first 300 chars)
                    snippet = emb.content[:300] + "..." if len(emb.content) > 300 else emb.content
                    
                    search_result = SearchResult(
                        source=source,
                        content=emb.content,
                        snippet=snippet,
                        relevance_score=similarity
                    )
                    results.append(search_result)
                
                # Log search query
                processing_time = (time.time() - start_time) * 1000
                await self._log_search_query(session, repository, query, max_results, 
                                           min_similarity, document_types, len(results), 
                                           processing_time, client_info)
                
                logger.info(f"Semantic search for '{query[:50]}...' in {repository}: {len(results)} results in {processing_time:.0f}ms")
                return results
                
        except Exception as e:
            logger.error(f"Failed to search documents in {repository}: {e}")
            raise
            
    async def get_repository_status(self, repository: str) -> Dict[str, Any]:
        """Get indexing status for a repository."""
        async with self.db_manager.get_session() as session:
            repo_index = await self._get_repository_index(session, repository)
            
            if not repo_index:
                return {"status": "not_indexed", "repository": repository}
                
            # Get document counts by type
            result = await session.execute(
                select(
                    DocumentEmbedding.document_type,
                    func.count(DocumentEmbedding.id)
                ).where(
                    DocumentEmbedding.repository == repository
                ).group_by(DocumentEmbedding.document_type)
            )
            
            doc_counts = dict(result.all())
            
            return {
                "repository": repository,
                "status": "indexed" if repo_index.is_indexed else "not_indexed",
                "indexing_in_progress": repo_index.indexing_in_progress,
                "last_indexed": repo_index.last_indexed_at.isoformat() if repo_index.last_indexed_at else None,
                "total_documents": repo_index.total_documents,
                "documents_by_type": doc_counts,
                "last_error": repo_index.last_error,
                "created_at": repo_index.created_at.isoformat(),
                "updated_at": repo_index.updated_at.isoformat()
            }
            
    async def delete_repository_index(self, repository: str) -> bool:
        """Delete all indexed data for a repository."""
        async with self.db_manager.get_session() as session:
            # Delete embeddings
            await session.execute(
                delete(DocumentEmbedding).where(DocumentEmbedding.repository == repository)
            )
            
            # Delete repository index
            await session.execute(
                delete(RepositoryIndex).where(RepositoryIndex.repository == repository)
            )
            
            await session.commit()
            
            logger.info(f"Deleted index for repository: {repository}")
            return True
            
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        vec1_np = np.array(vec1)
        vec2_np = np.array(vec2)
        
        dot_product = np.dot(vec1_np, vec2_np)
        norm1 = np.linalg.norm(vec1_np)
        norm2 = np.linalg.norm(vec2_np)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        return float(dot_product / (norm1 * norm2))
        
    async def _gather_repository_documents(self, owner: str, repo: str) -> List[Dict[str, Any]]:
        """Gather all documents from a repository."""
        documents = []
        
        try:
            # Get repository info
            repo_info = await self.github_client.get_repository_info(owner, repo)
            
            # Common documentation file patterns
            doc_patterns = [
                "README.md", "readme.md", "README.rst", "readme.rst",
                "CONTRIBUTING.md", "contributing.md",
                "CHANGELOG.md", "changelog.md", "HISTORY.md",
                "LICENSE", "license", "LICENSE.md", "license.md"
            ]
            
            # Try to get each documentation file
            for doc_path in doc_patterns:
                try:
                    doc_content = await self.github_client.get_file_content(owner, repo, doc_path)
                    documents.append({
                        'type': 'documentation' if 'readme' in doc_path.lower() else 'readme',
                        'path': doc_path,
                        'title': doc_path,
                        'content': doc_content.content,
                        'url': f"https://github.com/{owner}/{repo}/blob/{repo_info.default_branch}/{doc_path}",
                        'last_modified': doc_content.last_modified
                    })
                    logger.info(f"Found document: {doc_path}")
                except Exception:
                    # File doesn't exist, continue
                    pass
            
            # Get issues if available
            try:
                issues = await self.github_client.get_repository_issues(owner, repo, limit=50)
                for issue in issues:
                    documents.append({
                        'type': 'issue',
                        'path': f"issues/{issue.number}",
                        'title': issue.title,
                        'content': f"{issue.title}\n\n{issue.body}",
                        'url': issue.url,
                        'last_modified': issue.updated_at
                    })
                logger.info(f"Found {len(issues)} issues")
            except Exception as e:
                logger.warning(f"Could not fetch issues: {e}")
            
            # Get some code samples
            try:
                code_snippets = await self.github_client.search_code(owner, repo, "function class", limit=20)
                for snippet in code_snippets:
                    documents.append({
                        'type': 'code',
                        'path': snippet.file_path,
                        'title': f"Code in {snippet.file_path}",
                        'content': snippet.content,
                        'url': f"https://github.com/{owner}/{repo}/blob/{repo_info.default_branch}/{snippet.file_path}",
                        'last_modified': None
                    })
                logger.info(f"Found {len(code_snippets)} code snippets")
            except Exception as e:
                logger.warning(f"Could not fetch code snippets: {e}")
                    
        except Exception as e:
            logger.error(f"Failed to gather documents for {owner}/{repo}: {e}")
            
        logger.info(f"Gathered {len(documents)} documents from {owner}/{repo}")
        return documents
        
    async def _store_document_embeddings(self, session: AsyncSession, repository: str, 
                                       documents: List[Dict[str, Any]]) -> int:
        """Store document embeddings in the database."""
        stored_count = 0
        
        for doc in documents:
            try:
                # Generate content hash
                content_hash = hashlib.sha256(doc['content'].encode()).hexdigest()
                
                # Check if embedding already exists and is up to date
                existing = await session.execute(
                    select(DocumentEmbedding).where(
                        and_(
                            DocumentEmbedding.repository == repository,
                            DocumentEmbedding.path == doc['path'],
                            DocumentEmbedding.content_hash == content_hash
                        )
                    )
                )
                
                if existing.scalar():
                    continue  # Skip if already exists with same content
                
                # Generate embedding
                embedding = self.model.encode([doc['content']])[0].tolist()
                
                # Create document embedding record
                doc_embedding = DocumentEmbedding(
                    repository=repository,
                    document_type=doc['type'],
                    path=doc['path'],
                    title=doc.get('title'),
                    content=doc['content'],
                    content_hash=content_hash,
                    embedding=embedding,
                    embedding_model=self.model_name,
                    url=doc.get('url'),
                    file_size=len(doc['content']),
                    last_modified=doc.get('last_modified')
                )
                
                session.add(doc_embedding)
                stored_count += 1
                
                # Commit in batches
                if stored_count % 50 == 0:
                    await session.commit()
                    
            except Exception as e:
                logger.error(f"Failed to store embedding for {doc['path']}: {e}")
                continue
                
        # Final commit
        await session.commit()
        return stored_count
        
    async def _get_repository_index(self, session: AsyncSession, repository: str) -> Optional[RepositoryIndex]:
        """Get repository index record."""
        result = await session.execute(
            select(RepositoryIndex).where(RepositoryIndex.repository == repository)
        )
        return result.scalar()
        
    async def _needs_reindex(self, session: AsyncSession, repository: str, 
                           repo_info, force: bool = False) -> bool:
        """Check if repository needs reindexing."""
        if force:
            return True
            
        repo_index = await self._get_repository_index(session, repository)
        
        if not repo_index or not repo_index.is_indexed:
            return True
            
        # Check if repository was updated since last index
        repo_updated = repo_info.last_updated
        if repo_updated and repo_index.repository_updated_at:
            if repo_updated > repo_index.repository_updated_at:
                return True
                
        return False
        
    async def _update_indexing_status(self, session: AsyncSession, repository: str, 
                                    in_progress: bool, error: Optional[str] = None):
        """Update repository indexing status."""
        repo_index = await self._get_repository_index(session, repository)
        
        if repo_index:
            repo_index.indexing_in_progress = in_progress
            if error:
                repo_index.last_error = error
                repo_index.error_count += 1
        else:
            repo_index = RepositoryIndex(
                repository=repository,
                indexing_in_progress=in_progress,
                last_error=error,
                error_count=1 if error else 0
            )
            session.add(repo_index)
            
        await session.commit()
        
    async def _update_repository_index(self, session: AsyncSession, repository: str,
                                     repo_info, document_count: int):
        """Update repository index after successful indexing."""
        repo_index = await self._get_repository_index(session, repository)
        
        if not repo_index:
            repo_index = RepositoryIndex(repository=repository)
            session.add(repo_index)
            
        repo_index.is_indexed = True
        repo_index.indexing_in_progress = False
        repo_index.last_indexed_at = datetime.utcnow()
        repo_index.total_documents = document_count
        repo_index.default_branch = repo_info.default_branch
        repo_index.last_error = None
        
        # Use the repository info's last_updated field
        repo_index.repository_updated_at = repo_info.last_updated
            
        await session.commit()
        
    async def _clear_repository_embeddings(self, session: AsyncSession, repository: str):
        """Clear existing embeddings for a repository."""
        await session.execute(
            delete(DocumentEmbedding).where(DocumentEmbedding.repository == repository)
        )
        await session.commit()
        
    async def _log_search_query(self, session: AsyncSession, repository: str, query: str,
                              max_results: int, min_similarity: float, document_types: Optional[List[str]],
                              results_count: int, processing_time: float, client_info: Optional[Dict[str, Any]]):
        """Log search query for analytics."""
        try:
            query_hash = hashlib.sha256(query.encode()).hexdigest()
            
            search_log = SearchQuery(
                repository=repository,
                query_text=query,
                query_hash=query_hash,
                max_results=max_results,
                min_similarity=min_similarity,
                document_types=','.join(document_types) if document_types else None,
                results_count=results_count,
                processing_time_ms=processing_time,
                client_ip=client_info.get('ip') if client_info else None,
                user_agent=client_info.get('user_agent') if client_info else None
            )
            
            session.add(search_log)
            await session.commit()
            
        except Exception as e:
            logger.warning(f"Failed to log search query: {e}")
            # Don't raise - this is non-critical
