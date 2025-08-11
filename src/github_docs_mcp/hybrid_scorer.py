"""Hybrid relevance scoring service combining TF-IDF and semantic similarity."""

import asyncio
import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import re
import pickle
import hashlib
from pathlib import Path

from github_docs_mcp.models import SearchResult, SourceReference

logger = logging.getLogger(__name__)


class HybridRelevanceScorer:
    """Hybrid relevance scoring using TF-IDF and semantic similarity."""
    
    def __init__(self, 
                 model_name: str = "all-MiniLM-L6-v2",
                 tfidf_weight: float = 0.3,
                 semantic_weight: float = 0.7,
                 cache_dir: str = ".cache/embeddings"):
        """
        Initialize the hybrid scorer.
        
        Args:
            model_name: Sentence transformer model name
            tfidf_weight: Weight for TF-IDF score (0.0 to 1.0)
            semantic_weight: Weight for semantic similarity (0.0 to 1.0)
            cache_dir: Directory for caching embeddings
        """
        self.model_name = model_name
        self.tfidf_weight = tfidf_weight
        self.semantic_weight = semantic_weight
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.sentence_transformer: Optional[SentenceTransformer] = None
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            ngram_range=(1, 2),
            max_df=0.8,
            min_df=2
        )
        
        # Cache for embeddings
        self.embedding_cache: Dict[str, np.ndarray] = {}
        self.initialized = False
        
    async def initialize(self):
        """Initialize the sentence transformer model."""
        if not self.initialized:
            try:
                # Load sentence transformer in a thread to avoid blocking
                loop = asyncio.get_event_loop()
                self.sentence_transformer = await loop.run_in_executor(
                    None, 
                    lambda: SentenceTransformer(self.model_name)
                )
                
                # Load cached embeddings
                await self._load_embedding_cache()
                
                self.initialized = True
                logger.info(f"Hybrid relevance scorer initialized with model: {self.model_name}")
                
            except Exception as e:
                logger.error(f"Failed to initialize sentence transformer: {e}")
                logger.info("Will fall back to TF-IDF only scoring")
                
    async def cleanup(self):
        """Clean up resources."""
        if self.sentence_transformer:
            # Save embedding cache
            await self._save_embedding_cache()
        self.initialized = False
        logger.info("Hybrid relevance scorer cleaned up")
        
    async def score_relevance(self, 
                            query: str, 
                            documents: List[str],
                            source_refs: List[SourceReference],
                            top_k: int = 5) -> List[Tuple[int, float, Dict[str, float]]]:
        """
        Score document relevance using hybrid approach.
        
        Args:
            query: Search query
            documents: List of document texts
            source_refs: List of source references for context
            top_k: Number of top results to return
            
        Returns:
            List of (doc_index, combined_score, score_breakdown) tuples
        """
        if not documents:
            return []
            
        try:
            # Get TF-IDF scores
            tfidf_scores = await self._compute_tfidf_scores(query, documents)
            
            # Get semantic similarity scores
            semantic_scores = await self._compute_semantic_scores(query, documents)
            
            # Combine scores
            combined_scores = []
            for i, (tfidf_score, semantic_score) in enumerate(zip(tfidf_scores, semantic_scores)):
                # Apply source type boosting
                source_boost = self._get_source_boost(source_refs[i] if i < len(source_refs) else None)
                
                # Hybrid score calculation
                hybrid_score = (
                    self.tfidf_weight * tfidf_score + 
                    self.semantic_weight * semantic_score
                ) * source_boost
                
                score_breakdown = {
                    'tfidf': float(tfidf_score),
                    'semantic': float(semantic_score),
                    'source_boost': float(source_boost),
                    'hybrid': float(hybrid_score)
                }
                
                combined_scores.append((i, hybrid_score, score_breakdown))
                
            # Sort by combined score and return top K
            combined_scores.sort(key=lambda x: x[1], reverse=True)
            return combined_scores[:top_k]
            
        except Exception as e:
            logger.error(f"Error in hybrid scoring: {e}")
            # Fallback to simple TF-IDF
            return await self._fallback_tfidf_scoring(query, documents, top_k)
            
    async def _compute_tfidf_scores(self, query: str, documents: List[str]) -> List[float]:
        """Compute TF-IDF based relevance scores."""
        try:
            # Prepare corpus (documents + query)
            corpus = documents + [query]
            
            # Fit TF-IDF vectorizer
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus)
            
            # Get query vector (last item)
            query_vector = tfidf_matrix[-1]
            doc_vectors = tfidf_matrix[:-1]
            
            # Compute cosine similarity
            similarities = cosine_similarity(query_vector, doc_vectors).flatten()
            
            return similarities.tolist()
            
        except Exception as e:
            logger.error(f"TF-IDF scoring error: {e}")
            # Return uniform scores as fallback
            return [0.5] * len(documents)
            
    async def _compute_semantic_scores(self, query: str, documents: List[str]) -> List[float]:
        """Compute semantic similarity scores using sentence transformers."""
        if not self.sentence_transformer:
            logger.debug("Sentence transformer not available, using TF-IDF fallback")
            return [0.5] * len(documents)  # Neutral score when semantic analysis unavailable
            
        try:
            # Get embeddings (with caching)
            query_embedding = await self._get_embedding(query)
            doc_embeddings = []
            
            for doc in documents:
                embedding = await self._get_embedding(doc)
                doc_embeddings.append(embedding)
                
            # Compute cosine similarities
            similarities = []
            for doc_embedding in doc_embeddings:
                similarity = np.dot(query_embedding, doc_embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
                )
                similarities.append(float(similarity))
                
            return similarities
            
        except Exception as e:
            logger.error(f"Semantic scoring error: {e}")
            return [0.5] * len(documents)
            
    async def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text with caching."""
        # Create cache key
        text_hash = hashlib.md5(text.encode()).hexdigest()
        cache_key = f"{self.model_name}_{text_hash}"
        
        # Check cache first
        if cache_key in self.embedding_cache:
            return self.embedding_cache[cache_key]
            
        # Compute embedding
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None,
            lambda: self.sentence_transformer.encode(text, convert_to_numpy=True)
        )
        
        # Cache the result
        self.embedding_cache[cache_key] = embedding
        
        return embedding
        
    def _get_source_boost(self, source_ref: Optional[SourceReference]) -> float:
        """Apply boosting based on source type and characteristics."""
        if not source_ref:
            return 1.0
            
        boost = 1.0
        
        # Boost based on source type
        source_type_boosts = {
            'readme': 1.3,           # README files are usually most important
            'documentation': 1.2,    # Official docs are valuable
            'code': 1.0,            # Code is neutral
            'issue': 0.9,           # Issues are less authoritative
            'discussion': 0.8       # Discussions are least authoritative
        }
        
        boost *= source_type_boosts.get(source_ref.type.lower(), 1.0)
        
        # Boost based on path characteristics
        path_lower = source_ref.path.lower()
        
        # Main documentation files
        if any(name in path_lower for name in ['readme', 'getting-started', 'quickstart', 'tutorial']):
            boost *= 1.2
            
        # API documentation
        if any(name in path_lower for name in ['api', 'reference', 'docs/']):
            boost *= 1.1
            
        # Configuration files (less relevant for general questions)
        if any(ext in path_lower for ext in ['.json', '.yml', '.yaml', '.toml', '.ini']):
            boost *= 0.8
            
        # Test files (usually less relevant)
        if any(name in path_lower for name in ['test', 'spec', '__test__']):
            boost *= 0.7
            
        return min(boost, 2.0)  # Cap boost at 2x
        
    async def _fallback_tfidf_scoring(self, query: str, documents: List[str], top_k: int) -> List[Tuple[int, float, Dict[str, float]]]:
        """Fallback to TF-IDF only scoring."""
        try:
            tfidf_scores = await self._compute_tfidf_scores(query, documents)
            
            results = []
            for i, score in enumerate(tfidf_scores):
                score_breakdown = {
                    'tfidf': float(score),
                    'semantic': 0.0,
                    'source_boost': 1.0,
                    'hybrid': float(score)
                }
                results.append((i, score, score_breakdown))
                
            results.sort(key=lambda x: x[1], reverse=True)
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"Fallback scoring error: {e}")
            # Return all documents with uniform scores
            return [(i, 0.5, {'tfidf': 0.5, 'semantic': 0.0, 'source_boost': 1.0, 'hybrid': 0.5}) 
                   for i in range(min(len(documents), top_k))]
                   
    async def _load_embedding_cache(self):
        """Load cached embeddings from disk."""
        cache_file = self.cache_dir / f"embeddings_{self.model_name.replace('/', '_')}.pkl"
        
        try:
            if cache_file.exists():
                loop = asyncio.get_event_loop()
                self.embedding_cache = await loop.run_in_executor(
                    None,
                    lambda: pickle.load(open(cache_file, 'rb'))
                )
                logger.info(f"Loaded {len(self.embedding_cache)} cached embeddings")
        except Exception as e:
            logger.warning(f"Failed to load embedding cache: {e}")
            self.embedding_cache = {}
            
    async def _save_embedding_cache(self):
        """Save embeddings cache to disk."""
        cache_file = self.cache_dir / f"embeddings_{self.model_name.replace('/', '_')}.pkl"
        
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: pickle.dump(self.embedding_cache, open(cache_file, 'wb'))
            )
            logger.info(f"Saved {len(self.embedding_cache)} embeddings to cache")
        except Exception as e:
            logger.warning(f"Failed to save embedding cache: {e}")
            
    def get_stats(self) -> Dict[str, Any]:
        """Get scorer statistics."""
        return {
            'model_name': self.model_name,
            'tfidf_weight': self.tfidf_weight,
            'semantic_weight': self.semantic_weight,
            'initialized': self.initialized,
            'cached_embeddings': len(self.embedding_cache),
            'semantic_available': self.sentence_transformer is not None
        }


class EnhancedSearchResult:
    """Enhanced search result with detailed scoring information."""
    
    def __init__(self, 
                 search_result: SearchResult,
                 relevance_score: float,
                 score_breakdown: Dict[str, float],
                 rank: int):
        self.search_result = search_result
        self.relevance_score = relevance_score
        self.score_breakdown = score_breakdown
        self.rank = rank
        
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API responses."""
        result_dict = {
            'content': self.search_result.content,
            'source': {
                'type': self.search_result.source.type,
                'url': self.search_result.source.url,
                'path': self.search_result.source.path,
                'title': self.search_result.source.title,
                'relevance_score': self.relevance_score
            },
            'snippet': self.search_result.snippet,
            'keywords': self.search_result.keywords,
            'rank': self.rank,
            'scoring': self.score_breakdown
        }
        return result_dict


async def test_hybrid_scorer():
    """Test function for the hybrid scorer."""
    print("Testing Hybrid Relevance Scorer...")
    
    # Sample documents
    documents = [
        "This is the README file for the project. It contains installation instructions and basic usage examples.",
        "API reference documentation explaining all the available functions and their parameters.",
        "Issue #123: Bug in the authentication module when using OAuth tokens.",
        "Configuration file with database settings and environment variables.",
        "Unit test file testing the core functionality of the application."
    ]
    
    # Sample source references
    source_refs = [
        SourceReference(type="readme", url="", path="README.md", title="README", relevance_score=0.0),
        SourceReference(type="documentation", url="", path="docs/api.md", title="API Docs", relevance_score=0.0),
        SourceReference(type="issue", url="", path="issues/123", title="Auth Bug", relevance_score=0.0),
        SourceReference(type="code", url="", path="config.json", title="Config", relevance_score=0.0),
        SourceReference(type="code", url="", path="tests/test_core.py", title="Tests", relevance_score=0.0),
    ]
    
    # Test query
    query = "How do I install and configure the application?"
    
    # Initialize scorer
    scorer = HybridRelevanceScorer()
    await scorer.initialize()
    
    # Score relevance
    results = await scorer.score_relevance(query, documents, source_refs, top_k=3)
    
    print(f"\nQuery: {query}")
    print(f"Top {len(results)} results:")
    
    for i, (doc_idx, score, breakdown) in enumerate(results, 1):
        print(f"\n{i}. Document {doc_idx} (Score: {score:.3f})")
        print(f"   Source: {source_refs[doc_idx].type} - {source_refs[doc_idx].path}")
        print(f"   TF-IDF: {breakdown['tfidf']:.3f}")
        print(f"   Semantic: {breakdown['semantic']:.3f}")
        print(f"   Source Boost: {breakdown['source_boost']:.3f}")
        print(f"   Text: {documents[doc_idx][:80]}...")
        
    # Get stats
    stats = scorer.get_stats()
    print(f"\nScorer Stats: {stats}")
    
    await scorer.cleanup()
    print("\nTest completed!")


if __name__ == "__main__":
    asyncio.run(test_hybrid_scorer())
