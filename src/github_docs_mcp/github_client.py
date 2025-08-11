"""GitHub API client for fetching repository data."""

import asyncio
import aiohttp
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
import base64

from github_docs_mcp.config import settings
from github_docs_mcp.models import RepositoryInfo, DocumentContent, IssueInfo, CodeSnippet

logger = logging.getLogger(__name__)


class GitHubClient:
    """Async GitHub API client."""
    
    def __init__(self):
        self.session: Optional[aiohttp.ClientSession] = None
        self.headers = {
            "Authorization": f"token {settings.github_token}",
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": f"{settings.mcp_server_name}/{settings.mcp_server_version}"
        }
        self.base_url = settings.github_api_url
        
    async def initialize(self):
        """Initialize the HTTP session."""
        self.session = aiohttp.ClientSession(
            headers=self.headers,
            timeout=aiohttp.ClientTimeout(total=30)
        )
        logger.info("GitHub client initialized")
        
    async def cleanup(self):
        """Clean up the HTTP session."""
        if self.session:
            await self.session.close()
        logger.info("GitHub client cleaned up")
        
    async def _make_request(self, url: str, params: Optional[Dict] = None) -> Dict[str, Any]:
        """Make an authenticated request to the GitHub API."""
        if not self.session:
            raise RuntimeError("GitHub client not initialized")
            
        try:
            async with self.session.get(url, params=params) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    response.raise_for_status()
        except aiohttp.ClientError as e:
            logger.error(f"GitHub API request failed: {e}")
            raise
            
    async def get_repository_info(self, owner: str, repo: str) -> RepositoryInfo:
        """Get basic information about a repository."""
        url = f"{self.base_url}/repos/{owner}/{repo}"
        
        try:
            data = await self._make_request(url)
            
            # Check for documentation
            doc_paths = await self._find_documentation_paths(owner, repo)
            has_readme = await self._check_file_exists(owner, repo, "README.md")
            
            return RepositoryInfo(
                owner=data["owner"]["login"],
                name=data["name"],
                full_name=data["full_name"],
                description=data.get("description"),
                url=data["html_url"],
                default_branch=data["default_branch"],
                language=data.get("language"),
                topics=data.get("topics", []),
                has_readme=has_readme,
                has_documentation=len(doc_paths) > 0,
                documentation_paths=doc_paths,
                open_issues_count=data["open_issues_count"],
                stars_count=data["stargazers_count"],
                forks_count=data["forks_count"],
                last_updated=datetime.fromisoformat(data["updated_at"].replace("Z", "+00:00"))
            )
        except Exception as e:
            logger.error(f"Error fetching repository info for {owner}/{repo}: {e}")
            raise
            
    async def get_file_content(self, owner: str, repo: str, path: str) -> DocumentContent:
        """Get the content of a file from the repository."""
        url = f"{self.base_url}/repos/{owner}/{repo}/contents/{path}"
        
        try:
            data = await self._make_request(url)
            
            if data["type"] != "file":
                raise ValueError(f"Path {path} is not a file")
                
            # Decode base64 content
            content = base64.b64decode(data["content"]).decode("utf-8")
            
            return DocumentContent(
                path=path,
                content=content,
                content_type=self._get_content_type(path),
                size=data["size"],
                encoding="utf-8"
            )
        except Exception as e:
            logger.error(f"Error fetching file content for {owner}/{repo}/{path}: {e}")
            raise
            
    async def get_repository_issues(self, owner: str, repo: str, 
                                   state: str = "all", 
                                   limit: int = 50) -> List[IssueInfo]:
        """Get issues from the repository."""
        url = f"{self.base_url}/repos/{owner}/{repo}/issues"
        params = {"state": state, "per_page": min(limit, 100)}
        
        try:
            data = await self._make_request(url, params)
            
            issues = []
            for issue_data in data:
                # Skip pull requests (they appear in issues API)
                if "pull_request" in issue_data:
                    continue
                    
                issues.append(IssueInfo(
                    number=issue_data["number"],
                    title=issue_data["title"],
                    body=issue_data.get("body", ""),
                    state=issue_data["state"],
                    url=issue_data["html_url"],
                    created_at=datetime.fromisoformat(issue_data["created_at"].replace("Z", "+00:00")),
                    updated_at=datetime.fromisoformat(issue_data["updated_at"].replace("Z", "+00:00")),
                    labels=[label["name"] for label in issue_data.get("labels", [])],
                    author=issue_data["user"]["login"],
                    comments_count=issue_data["comments"]
                ))
                
            return issues
        except Exception as e:
            logger.error(f"Error fetching issues for {owner}/{repo}: {e}")
            raise
            
    async def search_code(self, owner: str, repo: str, query: str, 
                         limit: int = 20) -> List[CodeSnippet]:
        """Search for code in the repository."""
        # GitHub code search API
        search_query = f"{query} repo:{owner}/{repo}"
        url = f"{self.base_url}/search/code"
        params = {"q": search_query, "per_page": min(limit, 100)}
        
        try:
            data = await self._make_request(url, params)
            
            snippets = []
            for item in data.get("items", []):
                # Get the actual file content to provide context
                try:
                    file_content = await self.get_file_content(owner, repo, item["path"])
                    
                    snippets.append(CodeSnippet(
                        file_path=item["path"],
                        content=file_content.content,
                        language=self._detect_language(item["path"]),
                        start_line=1,  # GitHub API doesn't provide line numbers for code search
                        end_line=len(file_content.content.split("\n")),
                        context=f"Found in {item['path']}"
                    ))
                except Exception as e:
                    logger.warning(f"Could not fetch content for {item['path']}: {e}")
                    continue
                    
            return snippets
        except Exception as e:
            logger.error(f"Error searching code in {owner}/{repo}: {e}")
            raise
            
    async def _find_documentation_paths(self, owner: str, repo: str) -> List[str]:
        """Find documentation files in the repository."""
        doc_patterns = [
            "docs/", "doc/", "documentation/", "DOC/", "DOCS/",
            "README.md", "readme.md", "README.rst", "readme.rst",
            "CONTRIBUTING.md", "contributing.md",
            "CHANGELOG.md", "changelog.md", "HISTORY.md",
            "LICENSE", "license", "LICENSE.md", "license.md"
        ]
        
        found_paths = []
        
        for pattern in doc_patterns:
            try:
                if await self._check_file_exists(owner, repo, pattern):
                    found_paths.append(pattern)
            except:
                continue  # File doesn't exist, skip
                
        return found_paths
        
    async def _check_file_exists(self, owner: str, repo: str, path: str) -> bool:
        """Check if a file exists in the repository."""
        url = f"{self.base_url}/repos/{owner}/{repo}/contents/{path}"
        
        try:
            await self._make_request(url)
            return True
        except ValueError:
            return False
        except Exception:
            return False
            
    def _get_content_type(self, path: str) -> str:
        """Determine content type from file extension."""
        extension = path.lower().split(".")[-1]
        
        content_types = {
            "md": "markdown",
            "rst": "restructuredtext",
            "txt": "text",
            "py": "python",
            "js": "javascript",
            "ts": "typescript",
            "json": "json",
            "yaml": "yaml",
            "yml": "yaml",
            "toml": "toml",
            "ini": "ini",
            "cfg": "config"
        }
        
        return content_types.get(extension, "text")
        
    def _detect_language(self, file_path: str) -> str:
        """Detect programming language from file extension."""
        extension = file_path.lower().split(".")[-1]
        
        languages = {
            "py": "python",
            "js": "javascript",
            "ts": "typescript",
            "java": "java",
            "cpp": "cpp",
            "c": "c",
            "cs": "csharp",
            "go": "go",
            "rs": "rust",
            "rb": "ruby",
            "php": "php",
            "swift": "swift",
            "kt": "kotlin",
            "scala": "scala",
            "sh": "bash",
            "sql": "sql",
            "html": "html",
            "css": "css",
            "scss": "scss",
            "less": "less",
            "xml": "xml",
            "json": "json",
            "yaml": "yaml",
            "yml": "yaml",
            "toml": "toml",
            "md": "markdown",
            "rst": "restructuredtext"
        }
        
        return languages.get(extension, "text")
