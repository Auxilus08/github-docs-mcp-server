"""MCP Server implementation for GitHub repository documentation Q&A."""

import asyncio
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import time

from github_docs_mcp.config import settings
from github_docs_mcp.github_client import GitHubClient
from github_docs_mcp.openai_service import OpenAIService
from github_docs_mcp.hybrid_scorer import HybridRelevanceScorer, EnhancedSearchResult
from github_docs_mcp.semantic_search import SemanticSearchService
from github_docs_mcp.database import DatabaseManager
from github_docs_mcp.models import (
    QuestionRequest, QuestionResponse, SourceReference, SearchResult,
    MCPToolDefinition, DocumentContent, IssueInfo, CodeSnippet
)

logger = logging.getLogger(__name__)


class MCPServer:
    """Model Context Protocol server for GitHub documentation Q&A."""
    
    def __init__(self):
        self.github_client = GitHubClient()
        self.openai_service = OpenAIService()
        self.hybrid_scorer = HybridRelevanceScorer(
            model_name=settings.semantic_model_name,
            tfidf_weight=settings.tfidf_weight,
            semantic_weight=settings.semantic_weight,
            cache_dir=settings.embedding_cache_dir
        )
        self.db_manager = DatabaseManager()
        self.semantic_search = SemanticSearchService(
            db_manager=self.db_manager,
            model_name=settings.semantic_model_name
        )
        self.cache: Dict[str, Any] = {}
        self.initialized = False
        
    async def initialize(self):
        """Initialize the MCP server."""
        if not self.initialized:
            await self.db_manager.initialize()
            await self.github_client.initialize()
            await self.openai_service.initialize()
            await self.hybrid_scorer.initialize()
            await self.semantic_search.initialize()
            self.initialized = True
            logger.info("MCP Server initialized")
            
    async def cleanup(self):
        """Clean up server resources."""
        await self.github_client.cleanup()
        await self.openai_service.cleanup()
        await self.hybrid_scorer.cleanup()
        await self.semantic_search.cleanup()
        await self.db_manager.cleanup()
        self.initialized = False
        logger.info("MCP Server cleaned up")
        
    async def process_question(self, repository: str, question: str,
                             include_code: bool = True,
                             include_issues: bool = True,
                             max_results: int = 5) -> QuestionResponse:
        """Process a natural language question about a GitHub repository."""
        start_time = time.time()
        
        try:
            if "/" not in repository:
                raise ValueError(f"Invalid repository format: {repository}. Expected 'owner/repo'")
                
            owner, repo = repository.split("/", 1)
            
            # Validate repository exists first
            try:
                repo_info = await self.github_client.get_repository_info(owner, repo)
            except Exception as e:
                if "not found" in str(e).lower() or "404" in str(e):
                    from github_docs_mcp.exceptions import RepositoryNotFoundError
                    raise RepositoryNotFoundError(repository)
                raise
            
            # Gather all relevant content with initial scoring
            all_sources = await self._gather_all_sources(
                owner, repo, question, include_code, include_issues, max_results * 2
            )
            
            # Apply hybrid relevance scoring to get the best sources
            sources = await self._apply_hybrid_scoring(question, all_sources, max_results)
            
            # Generate answer from sources using OpenAI or fallback
            answer = await self._generate_answer(question, sources, repository)
            
            # Calculate confidence based on source quality and relevance
            confidence = self._calculate_confidence(sources)
            
            processing_time = int((time.time() - start_time) * 1000)
            
            return QuestionResponse(
                question=question,
                answer=answer,
                repository=repository,
                sources=[source.source for source in sources],
                confidence=confidence,
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            logger.error(f"Error processing question: {e}")
            raise
            
    async def _gather_all_sources(self, owner: str, repo: str, question: str,
                                include_code: bool, include_issues: bool,
                                max_results: int) -> List[SearchResult]:
        """Gather relevant sources from the repository."""
        sources = []
        
        # Get repository documentation
        try:
            repo_info = await self.github_client.get_repository_info(owner, repo)
            
            # Fetch README and documentation
            for doc_path in ["README.md"] + repo_info.documentation_paths:
                try:
                    doc_content = await self.github_client.get_file_content(owner, repo, doc_path)
                    relevance = self._calculate_text_relevance(question, doc_content.content)
                    
                    if relevance > 0.05:  # Lowered threshold for better matches
                        sources.append(SearchResult(
                            content=doc_content.content,
                            source=SourceReference(
                                type="readme" if "readme" in doc_path.lower() else "documentation",
                                url=f"https://github.com/{owner}/{repo}/blob/{repo_info.default_branch}/{doc_path}",
                                path=doc_path,
                                title=doc_path,
                                relevance_score=relevance
                            ),
                            snippet=self._extract_snippet(doc_content.content, question),
                            relevance_score=relevance,
                            keywords=self._extract_keywords(question)
                        ))
                except Exception as e:
                    logger.warning(f"Could not fetch {doc_path}: {e}")
                    
        except Exception as e:
            logger.error(f"Error gathering documentation sources: {e}")
            
        # Search for relevant code if requested
        if include_code:
            try:
                code_snippets = await self.github_client.search_code(
                    owner, repo, question, limit=max_results
                )
                
                for snippet in code_snippets:
                    relevance = self._calculate_text_relevance(question, snippet.content)
                    
                    sources.append(SearchResult(
                        content=snippet.content,
                        source=SourceReference(
                            type="code",
                            url=f"https://github.com/{owner}/{repo}/blob/main/{snippet.file_path}",
                            path=snippet.file_path,
                            title=f"Code in {snippet.file_path}",
                            relevance_score=relevance
                        ),
                        snippet=self._extract_snippet(snippet.content, question),
                        relevance_score=relevance,
                        keywords=self._extract_keywords(question)
                    ))
                    
            except Exception as e:
                logger.warning(f"Error searching code: {e}")
                
        # Search issues if requested
        if include_issues:
            try:
                issues = await self.github_client.get_repository_issues(
                    owner, repo, state="all", limit=max_results
                )
                
                for issue in issues:
                    # Combine title and body for relevance calculation
                    issue_text = f"{issue.title}\n{issue.body}"
                    relevance = self._calculate_text_relevance(question, issue_text)
                    
                    if relevance > 0.05:  # Lowered threshold for better matches
                        sources.append(SearchResult(
                            content=issue_text,
                            source=SourceReference(
                                type="issue",
                                url=issue.url,
                                path=f"issues/{issue.number}",
                                title=issue.title,
                                relevance_score=relevance
                            ),
                            snippet=self._extract_snippet(issue_text, question),
                            relevance_score=relevance,
                            keywords=self._extract_keywords(question)
                        ))
                        
            except Exception as e:
                logger.warning(f"Error searching issues: {e}")
                
        # Sort by relevance and return all sources for hybrid scoring
        sources.sort(key=lambda x: x.relevance_score, reverse=True)
        return sources  # Return all sources for hybrid scoring
        
    async def _apply_hybrid_scoring(self, question: str, sources: List[SearchResult], 
                                  max_results: int) -> List[SearchResult]:
        """Apply hybrid relevance scoring to select the best sources."""
        if not sources:
            return []
            
        try:
            # Prepare data for hybrid scoring
            documents = [source.content for source in sources]
            source_refs = [source.source for source in sources]
            
            # Get hybrid scores
            scored_results = await self.hybrid_scorer.score_relevance(
                query=question,
                documents=documents,
                source_refs=source_refs,
                top_k=max_results
            )
            
            # Create enhanced search results with new scores
            enhanced_sources = []
            for doc_idx, hybrid_score, score_breakdown in scored_results:
                original_source = sources[doc_idx]
                
                # Update the source with hybrid score
                updated_source = SearchResult(
                    content=original_source.content,
                    source=SourceReference(
                        type=original_source.source.type,
                        url=original_source.source.url,
                        path=original_source.source.path,
                        title=original_source.source.title,
                        relevance_score=hybrid_score  # Use hybrid score
                    ),
                    snippet=original_source.snippet,
                    relevance_score=hybrid_score,
                    keywords=original_source.keywords
                )
                
                enhanced_sources.append(updated_source)
                
                # Log detailed scoring for debugging
                logger.debug(f"Hybrid scoring - {original_source.source.path}: "
                           f"TF-IDF={score_breakdown.get('tfidf', 0):.3f}, "
                           f"Semantic={score_breakdown.get('semantic', 0):.3f}, "
                           f"Boost={score_breakdown.get('source_boost', 1):.3f}, "
                           f"Final={hybrid_score:.3f}")
                
            logger.info(f"Applied hybrid scoring: selected {len(enhanced_sources)} from {len(sources)} sources")
            return enhanced_sources
            
        except Exception as e:
            logger.error(f"Error in hybrid scoring: {e}")
            logger.info("Falling back to original relevance scores")
            # Fallback to original scoring
            sources.sort(key=lambda x: x.relevance_score, reverse=True)
            return sources[:max_results]
        
    async def _generate_answer(self, question: str, sources: List[SearchResult], 
                             repository: str) -> str:
        """Generate an answer based on the question and gathered sources."""
        try:
            # Use OpenAI service for AI-powered responses
            answer = await self.openai_service.generate_answer(question, sources, repository)
            logger.info(f"Generated answer using {'OpenAI' if self.openai_service.is_available() else 'fallback template'}")
            return answer
        except Exception as e:
            logger.error(f"Error in answer generation: {e}")
            # Final fallback to simple template
            return self._basic_fallback_answer(question, sources, repository)
            
    def _basic_fallback_answer(self, question: str, sources: List[SearchResult], 
                             repository: str) -> str:
        """Basic fallback answer when all else fails."""
        if not sources:
            return f"I couldn't find relevant information to answer your question about `{repository}`. Please try rephrasing your question or check the repository directly."
            
        # Simple concatenation of source snippets
        answer_parts = [
            f"Based on the repository `{repository}`, here's what I found:",
            ""
        ]
        
        for i, source in enumerate(sources[:3], 1):
            answer_parts.append(f"**{i}. From {source.source.path}:**")
            answer_parts.append(source.snippet)
            answer_parts.append("")
            
        answer_parts.extend([
            "**Sources:**",
            ""
        ])
        
        for i, source in enumerate(sources[:3], 1):
            answer_parts.append(f"- [{source.source.path}]({source.source.url})")
            
        return "\n".join(answer_parts)
        
    def _calculate_text_relevance(self, question: str, text: str) -> float:
        """Calculate relevance score between question and text."""
        import re
        
        # Clean and normalize text
        question_clean = re.sub(r'[^\w\s]', '', question.lower())
        text_clean = re.sub(r'[^\w\s]', '', text.lower())
        
        question_words = set(question_clean.split())
        text_words = set(text_clean.split())
        
        if not question_words:
            return 0.0
        
        # Remove common stop words for better matching
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'do', 'does', 'did', 'how', 'what', 'when', 'where', 'why', 'which'}
        question_words = question_words - stop_words
        
        if not question_words:
            return 0.1  # Fallback relevance
        
        # Calculate intersection
        intersection = question_words.intersection(text_words)
        
        # Use ratio instead of Jaccard for better scoring
        relevance = len(intersection) / len(question_words)
        
        # Boost relevance for exact phrase matches
        for word in question_words:
            if word in text_clean:
                relevance += 0.1
        
        # Cap at 1.0
        return min(relevance, 1.0)
        
    def _extract_snippet(self, text: str, question: str, max_length: int = 500) -> str:
        """Extract a relevant snippet from text based on the question."""
        import re
        
        # Split into sentences/paragraphs
        sentences = re.split(r'[.!?]\s+', text)
        paragraphs = text.split('\n\n')
        
        question_words = set(re.sub(r'[^\w\s]', '', question.lower()).split())
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        question_words = question_words - stop_words
        
        best_snippet = ""
        best_score = 0
        
        # Try paragraphs first (better context)
        for para in paragraphs[:10]:  # Check first 10 paragraphs
            para_words = set(re.sub(r'[^\w\s]', '', para.lower()).split())
            score = len(question_words.intersection(para_words))
            
            if score > best_score and len(para.strip()) > 50:
                best_score = score
                best_snippet = para.strip()
        
        # Fallback to sentences if no good paragraph found
        if best_score == 0:
            for sentence in sentences[:20]:  # Check first 20 sentences
                sentence_words = set(re.sub(r'[^\w\s]', '', sentence.lower()).split())
                score = len(question_words.intersection(sentence_words))
                
                if score > best_score and len(sentence.strip()) > 30:
                    best_score = score
                    best_snippet = sentence.strip()
        
        # Truncate if too long
        if len(best_snippet) > max_length:
            best_snippet = best_snippet[:max_length] + "..."
        
        # Fallback to beginning of text
        if not best_snippet:
            best_snippet = text[:max_length] + ("..." if len(text) > max_length else "")
        
        return best_snippet
        
    def _extract_keywords(self, question: str) -> List[str]:
        """Extract keywords from a question."""
        # Simple keyword extraction (replace with NLP in production)
        stop_words = {"what", "how", "why", "when", "where", "is", "are", "do", "does", "can", "the", "a", "an"}
        words = [word.lower() for word in question.split() if word.lower() not in stop_words]
        return words
        
    def _calculate_confidence(self, sources: List[SearchResult]) -> float:
        """Calculate confidence score based on source quality."""
        if not sources:
            return 0.0
            
        # Simple confidence calculation based on source relevance
        avg_relevance = sum(source.relevance_score for source in sources) / len(sources)
        return min(avg_relevance * 2, 1.0)  # Scale and cap at 1.0
        
    async def search_documents(self, repository: str, query: str,
                             max_results: int = 10, min_similarity: float = 0.3,
                             document_types: Optional[List[str]] = None,
                             client_info: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """Search documents using semantic similarity."""
        try:
            if "/" not in repository:
                raise ValueError(f"Invalid repository format: {repository}. Expected 'owner/repo'")
                
            # Validate repository exists
            owner, repo = repository.split("/", 1)
            try:
                await self.github_client.get_repository_info(owner, repo)
            except Exception as e:
                if "not found" in str(e).lower() or "404" in str(e):
                    from github_docs_mcp.exceptions import RepositoryNotFoundError
                    raise RepositoryNotFoundError(repository)
                raise
                
            # Use semantic search service
            results = await self.semantic_search.search_documents(
                repository=repository,
                query=query,
                max_results=max_results,
                min_similarity=min_similarity,
                document_types=document_types,
                client_info=client_info
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching documents: {e}")
            raise
            
    async def index_repository(self, repository: str, force_reindex: bool = False) -> Dict[str, Any]:
        """Index a repository for semantic search."""
        try:
            if "/" not in repository:
                raise ValueError(f"Invalid repository format: {repository}. Expected 'owner/repo'")
                
            # Validate repository exists
            owner, repo = repository.split("/", 1)
            try:
                await self.github_client.get_repository_info(owner, repo)
            except Exception as e:
                if "not found" in str(e).lower() or "404" in str(e):
                    from github_docs_mcp.exceptions import RepositoryNotFoundError
                    raise RepositoryNotFoundError(repository)
                raise
                
            # Use semantic search service
            result = await self.semantic_search.index_repository(repository, force_reindex)
            return result
            
        except Exception as e:
            logger.error(f"Error indexing repository: {e}")
            raise
            
    async def get_repository_index_status(self, repository: str) -> Dict[str, Any]:
        """Get indexing status for a repository."""
        try:
            if "/" not in repository:
                raise ValueError(f"Invalid repository format: {repository}. Expected 'owner/repo'")
                
            result = await self.semantic_search.get_repository_status(repository)
            return result
            
        except Exception as e:
            logger.error(f"Error getting repository status: {e}")
            raise
            
    async def delete_repository_index(self, repository: str) -> bool:
        """Delete all indexed data for a repository."""
        try:
            if "/" not in repository:
                raise ValueError(f"Invalid repository format: {repository}. Expected 'owner/repo'")
                
            result = await self.semantic_search.delete_repository_index(repository)
            return result
            
        except Exception as e:
            logger.error(f"Error deleting repository index: {e}")
            raise
        
    async def get_available_tools(self) -> List[MCPToolDefinition]:
        """Get list of available MCP tools."""
        return [
            MCPToolDefinition(
                name="ask_question",
                description="Ask a natural language question about a GitHub repository",
                parameters={
                    "type": "object",
                    "properties": {
                        "repository": {"type": "string", "description": "Repository in format 'owner/repo'"},
                        "question": {"type": "string", "description": "Natural language question"},
                        "include_code": {"type": "boolean", "default": True},
                        "include_issues": {"type": "boolean", "default": True},
                        "max_results": {"type": "integer", "default": 5}
                    },
                    "required": ["repository", "question"]
                },
                examples=[
                    {
                        "repository": "microsoft/vscode",
                        "question": "How do I create a new extension?",
                        "include_code": True,
                        "include_issues": False
                    }
                ]
            ),
            MCPToolDefinition(
                name="search_docs",
                description="Search repository documents using semantic similarity",
                parameters={
                    "type": "object",
                    "properties": {
                        "repository": {"type": "string", "description": "Repository in format 'owner/repo'"},
                        "query": {"type": "string", "description": "Search query"},
                        "max_results": {"type": "integer", "default": 10},
                        "min_similarity": {"type": "number", "default": 0.3},
                        "document_types": {"type": "array", "items": {"type": "string"}, "description": "Filter by document types"}
                    },
                    "required": ["repository", "query"]
                },
                examples=[
                    {
                        "repository": "microsoft/vscode",
                        "query": "extension development guide",
                        "max_results": 5,
                        "min_similarity": 0.4
                    }
                ]
            ),
            MCPToolDefinition(
                name="index_repository",
                description="Index a repository for semantic search",
                parameters={
                    "type": "object",
                    "properties": {
                        "repository": {"type": "string", "description": "Repository in format 'owner/repo'"},
                        "force_reindex": {"type": "boolean", "default": False}
                    },
                    "required": ["repository"]
                },
                examples=[
                    {
                        "repository": "microsoft/vscode",
                        "force_reindex": False
                    }
                ]
            ),
            MCPToolDefinition(
                name="repository_status",
                description="Get indexing status for a repository",
                parameters={
                    "type": "object",
                    "properties": {
                        "repository": {"type": "string", "description": "Repository in format 'owner/repo'"}
                    },
                    "required": ["repository"]
                },
                examples=[
                    {"repository": "microsoft/vscode"}
                ]
            ),
            MCPToolDefinition(
                name="get_repository_info",
                description="Get basic information about a GitHub repository",
                parameters={
                    "type": "object",
                    "properties": {
                        "owner": {"type": "string", "description": "Repository owner"},
                        "repo": {"type": "string", "description": "Repository name"}
                    },
                    "required": ["owner", "repo"]
                },
                examples=[
                    {"owner": "microsoft", "repo": "vscode"}
                ]
            ),
            MCPToolDefinition(
                name="search_code",
                description="Search for code snippets in a repository",
                parameters={
                    "type": "object",
                    "properties": {
                        "repository": {"type": "string", "description": "Repository in format 'owner/repo'"},
                        "query": {"type": "string", "description": "Search query"},
                        "limit": {"type": "integer", "default": 10}
                    },
                    "required": ["repository", "query"]
                },
                examples=[
                    {"repository": "microsoft/vscode", "query": "extension activation", "limit": 5}
                ]
            )
        ]
        
    async def call_tool(self, tool_name: str, params: Dict[str, Any]) -> Any:
        """Call a specific MCP tool with parameters."""
        if tool_name == "ask_question":
            return await self.process_question(**params)
        elif tool_name == "search_docs":
            return await self.search_documents(**params)
        elif tool_name == "index_repository":
            return await self.index_repository(**params)
        elif tool_name == "repository_status":
            return await self.get_repository_index_status(**params)
        elif tool_name == "get_repository_info":
            owner = params["owner"]
            repo = params["repo"]
            return await self.github_client.get_repository_info(owner, repo)
        elif tool_name == "search_code":
            repository = params["repository"]
            owner, repo = repository.split("/")
            query = params["query"]
            limit = params.get("limit", 10)
            return await self.github_client.search_code(owner, repo, query, limit)
        else:
            raise ValueError(f"Unknown tool: {tool_name}")
            
    async def get_service_status(self) -> Dict[str, Any]:
        """Get the status of all services."""
        return {
            "mcp_server": {
                "initialized": self.initialized,
                "status": "healthy" if self.initialized else "not_initialized"
            },
            "github_client": {
                "initialized": hasattr(self.github_client, 'session') and self.github_client.session is not None,
                "status": "healthy" if hasattr(self.github_client, 'session') and self.github_client.session is not None else "not_initialized"
            },
            "openai_service": await self.openai_service.health_check(),
            "hybrid_scorer": self.hybrid_scorer.get_stats(),
            "semantic_search": {
                "initialized": self.semantic_search.initialized,
                "status": "healthy" if self.semantic_search.initialized else "not_initialized",
                "model": self.semantic_search.model_name
            }
        }
