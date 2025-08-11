"""OpenAI service for generating AI-powered responses to GitHub repository questions."""

import asyncio
import logging
from typing import List, Optional, Dict, Any
import openai
from openai import AsyncOpenAI

from github_docs_mcp.config import settings
from github_docs_mcp.models import SearchResult, SourceReference

logger = logging.getLogger(__name__)


class OpenAIService:
    """Service for interacting with OpenAI GPT models."""
    
    def __init__(self):
        self.client: Optional[AsyncOpenAI] = None
        self.initialized = False
        
    async def initialize(self):
        """Initialize the OpenAI client."""
        if settings.openai_api_key:
            self.client = AsyncOpenAI(api_key=settings.openai_api_key)
            self.initialized = True
            logger.info("OpenAI service initialized")
        else:
            logger.warning("OpenAI API key not provided - AI features will be disabled")
            
    async def cleanup(self):
        """Clean up OpenAI service resources."""
        if self.client:
            await self.client.close()
        self.initialized = False
        logger.info("OpenAI service cleaned up")
        
    def is_available(self) -> bool:
        """Check if OpenAI service is available."""
        return self.initialized and self.client is not None
        
    async def generate_answer(self, question: str, sources: List[SearchResult], 
                            repository: str) -> str:
        """Generate an AI-powered answer using OpenAI GPT."""
        if not self.is_available():
            return self._generate_fallback_answer(question, sources, repository)
            
        try:
            # Prepare context from sources
            context = self._prepare_context(sources, repository)
            
            # Create the prompt
            prompt = self._create_prompt(question, context, repository)
            
            # Call OpenAI API
            response = await self.client.chat.completions.create(
                model=settings.openai_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert developer assistant specializing in GitHub repository analysis. "
                            "Your task is to answer questions about code repositories using the provided context. "
                            "Always provide accurate, helpful answers with proper Markdown formatting. "
                            "Include links to relevant source files when possible. "
                            "If you cannot find relevant information, be honest about limitations."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=settings.openai_max_tokens,
                temperature=settings.openai_temperature,
                presence_penalty=0.1,
                frequency_penalty=0.1
            )
            
            answer = response.choices[0].message.content.strip()
            
            # Add source links at the end
            answer = self._add_source_links(answer, sources)
            
            logger.info(f"Generated AI answer for question: {question[:50]}...")
            return answer
            
        except Exception as e:
            logger.error(f"Error generating AI answer: {e}")
            logger.info("Falling back to template response")
            return self._generate_fallback_answer(question, sources, repository)
            
    def _prepare_context(self, sources: List[SearchResult], repository: str) -> str:
        """Prepare context from sources for the AI prompt."""
        if not sources:
            return "No relevant sources found in the repository."
            
        context_parts = []
        
        # Add repository information
        context_parts.append(f"Repository: {repository}")
        context_parts.append("")
        
        # Add each source with metadata
        for i, source in enumerate(sources[:5], 1):  # Limit to top 5 sources
            source_info = source.source
            context_parts.append(f"## Source {i}: {source_info.type.title()} - {source_info.path}")
            context_parts.append(f"**URL:** {source_info.url}")
            context_parts.append(f"**Relevance:** {source_info.relevance_score:.2f}")
            context_parts.append("")
            
            # Add snippet or content (truncated if too long)
            content = source.snippet if len(source.snippet) < len(source.content) else source.content
            if len(content) > 1000:
                content = content[:1000] + "\n\n[Content truncated...]"
                
            context_parts.append("**Content:**")
            context_parts.append("```")
            context_parts.append(content)
            context_parts.append("```")
            context_parts.append("")
            
        return "\n".join(context_parts)
        
    def _create_prompt(self, question: str, context: str, repository: str) -> str:
        """Create the prompt for OpenAI."""
        return f"""Please answer the following question about the GitHub repository `{repository}`:

**Question:** {question}

**Context from Repository:**
{context}

**Instructions:**
1. Provide a clear, comprehensive answer based on the available context
2. Use proper Markdown formatting for readability
3. Include code examples when relevant (use appropriate language tags)
4. Reference specific files or sections when mentioning information
5. If the question cannot be fully answered with the available context, explain what information is missing
6. Keep the answer concise but informative
7. Do not include the source links section - this will be added separately

**Answer:**"""

    def _add_source_links(self, answer: str, sources: List[SearchResult]) -> str:
        """Add source links to the generated answer."""
        if not sources:
            return answer
            
        links_section = [
            "",
            "## 📚 Sources",
            ""
        ]
        
        for i, source in enumerate(sources[:5], 1):
            source_info = source.source
            links_section.append(
                f"{i}. **{source_info.type.title()}:** [{source_info.path}]({source_info.url})"
            )
            if source_info.title and source_info.title != source_info.path:
                links_section[-1] += f" - {source_info.title}"
                
        return answer + "\n" + "\n".join(links_section)
        
    def _generate_fallback_answer(self, question: str, sources: List[SearchResult], 
                                repository: str) -> str:
        """Generate a template-based fallback answer when OpenAI is not available."""
        if not sources:
            return self._no_sources_template(question, repository)
            
        # Use template-based response generation
        answer_parts = []
        
        # Header
        answer_parts.append(f"# Answer for: {question}")
        answer_parts.append("")
        answer_parts.append(f"Based on the available documentation and code in `{repository}`, here's what I found:")
        answer_parts.append("")
        
        # Process sources by type
        source_types = {}
        for source in sources[:5]:
            source_type = source.source.type
            if source_type not in source_types:
                source_types[source_type] = []
            source_types[source_type].append(source)
            
        # Add content by type
        for source_type, type_sources in source_types.items():
            answer_parts.append(f"## {source_type.title()} Information")
            answer_parts.append("")
            
            for source in type_sources:
                answer_parts.append(f"**From [{source.source.path}]({source.source.url}):**")
                answer_parts.append("")
                
                # Add relevant snippet
                snippet = source.snippet
                if len(snippet) > 500:
                    snippet = snippet[:500] + "..."
                    
                if source.source.type == "code":
                    answer_parts.append("```")
                    answer_parts.append(snippet)
                    answer_parts.append("```")
                else:
                    answer_parts.append(snippet)
                    
                answer_parts.append("")
                
        # Add recommendation to check sources
        answer_parts.append("## 💡 Recommendation")
        answer_parts.append("")
        answer_parts.append(
            "For the most accurate and up-to-date information, please refer to the "
            "source files linked above. The repository documentation and code contain "
            "the definitive answers to your questions."
        )
        
        return "\n".join(answer_parts)
        
    def _no_sources_template(self, question: str, repository: str) -> str:
        """Template for when no sources are found."""
        return f"""# No Relevant Information Found

I couldn't find specific information to answer your question: **{question}**

This might be because:
- The question is about functionality not yet documented in `{repository}`
- The search terms didn't match the repository content
- The repository might not contain the type of information you're looking for

## 💡 Suggestions

1. **Try rephrasing your question** with different keywords
2. **Check the repository directly** at [GitHub]({repository.replace('/', '/blob/main/')})
3. **Look for issues or discussions** that might address your question
4. **Consider reaching out to the repository maintainers** for specific questions

## 🔍 What I searched

I looked through:
- Repository documentation (README, docs, etc.)
- Code files and comments
- Open and closed issues

Please try a different question or check the repository directly for more information."""

    async def health_check(self) -> Dict[str, Any]:
        """Perform a health check on the OpenAI service."""
        if not self.is_available():
            return {
                "status": "unavailable",
                "reason": "OpenAI API key not configured",
                "features": {
                    "ai_answers": False,
                    "fallback_answers": True
                }
            }
            
        try:
            # Test with a simple completion
            response = await self.client.chat.completions.create(
                model=settings.openai_model,
                messages=[
                    {"role": "user", "content": "Say 'OK' if you can hear me."}
                ],
                max_tokens=5,
                temperature=0
            )
            
            return {
                "status": "healthy",
                "model": settings.openai_model,
                "features": {
                    "ai_answers": True,
                    "fallback_answers": True
                }
            }
            
        except Exception as e:
            logger.error(f"OpenAI health check failed: {e}")
            return {
                "status": "error",
                "reason": str(e),
                "features": {
                    "ai_answers": False,
                    "fallback_answers": True
                }
            }
