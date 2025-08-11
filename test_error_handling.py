#!/usr/bin/env python3
"""Test script for comprehensive error handling in the GitHub Docs MCP Server."""

import asyncio
import aiohttp
import json
import sys
from typing import Dict, Any, List

# Test configuration
BASE_URL = "http://localhost:8000"

class ErrorHandlingTester:
    """Test suite for comprehensive error handling."""
    
    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url
        self.results: List[Dict[str, Any]] = []
    
    async def run_test(self, session: aiohttp.ClientSession, test_name: str, 
                      method: str, url: str, data: Any = None, 
                      expected_status: int = None, expected_error: str = None) -> Dict[str, Any]:
        """Run a single test case."""
        print(f"\n🧪 Testing: {test_name}")
        
        try:
            kwargs = {"url": f"{self.base_url}{url}"}
            if data is not None:
                kwargs["json"] = data
            
            async with getattr(session, method.lower())(**kwargs) as response:
                status = response.status
                try:
                    result = await response.json()
                except:
                    result = await response.text()
                
                # Check expectations
                success = True
                if expected_status and status != expected_status:
                    success = False
                    print(f"❌ Status mismatch: got {status}, expected {expected_status}")
                
                if expected_error and (
                    expected_error not in str(result) and 
                    expected_error not in str(result).lower() and
                    not any(expected_error in str(val).lower() for val in result.values() if isinstance(result, dict))
                ):
                    success = False
                    print(f"❌ Error message mismatch: '{expected_error}' not in '{result}'")
                
                if success:
                    print(f"✅ Test passed: {status}")
                else:
                    print(f"❌ Test failed: {status}")
                
                test_result = {
                    "test_name": test_name,
                    "method": method,
                    "url": url,
                    "status": status,
                    "response": result,
                    "expected_status": expected_status,
                    "expected_error": expected_error,
                    "success": success
                }
                
                self.results.append(test_result)
                return test_result
                
        except Exception as e:
            print(f"❌ Test error: {e}")
            test_result = {
                "test_name": test_name,
                "method": method,
                "url": url,
                "error": str(e),
                "success": False
            }
            self.results.append(test_result)
            return test_result
    
    async def test_validation_errors(self, session: aiohttp.ClientSession):
        """Test input validation error handling."""
        print("\n🔍 Testing Validation Errors")
        
        # Test invalid repository format (FastAPI routing will return 404, which is acceptable)
        await self.run_test(
            session, "Invalid repository format (slashes)", 
            "GET", "/repository/invalid//repo", 
            expected_status=404  # FastAPI routing level, which is acceptable
        )
        
        # Test empty repository owner (FastAPI routing will return 404, which is acceptable)
        await self.run_test(
            session, "Empty repository owner", 
            "GET", "/repository//valid-repo", 
            expected_status=404  # FastAPI routing level, which is acceptable
        )
        
        # Test invalid question (too short)
        await self.run_test(
            session, "Question too short", 
            "POST", "/ask", 
            data={"repository": "microsoft/vscode", "question": "hi"},
            expected_status=422, expected_error="validation"
        )
        
        # Test invalid question (too long)
        long_question = "x" * 5001  # Exceed max length
        await self.run_test(
            session, "Question too long", 
            "POST", "/ask", 
            data={"repository": "microsoft/vscode", "question": long_question},
            expected_status=422, expected_error="validation"
        )
        
        # Test malformed repository format
        await self.run_test(
            session, "Malformed repository (no slash)", 
            "POST", "/ask", 
            data={"repository": "invalidrepo", "question": "How do I contribute?"},
            expected_status=422, expected_error="validation"
        )
    
    async def test_github_api_errors(self, session: aiohttp.ClientSession):
        """Test GitHub API error handling."""
        print("\n🔍 Testing GitHub API Errors")
        
        # Test non-existent repository
        await self.run_test(
            session, "Non-existent repository", 
            "GET", "/repository/nonexistent/fake-repo-12345", 
            expected_status=404, expected_error="not found"
        )
        
        await self.run_test(
            session, "Non-existent repository in ask", 
            "POST", "/ask", 
            data={"repository": "nonexistent/fake-repo-12345", "question": "How does this work?"},
            expected_status=404, expected_error="not found"
        )
        
        # Test private/unauthorized repository
        await self.run_test(
            session, "Private repository access", 
            "GET", "/repository/microsoft/private-internal-repo-12345", 
            expected_status=404, expected_error="not found"
        )
    
    async def test_mcp_tool_errors(self, session: aiohttp.ClientSession):
        """Test MCP tool error handling."""
        print("\n🔍 Testing MCP Tool Errors")
        
        # Test non-existent tool
        await self.run_test(
            session, "Non-existent MCP tool", 
            "POST", "/mcp/call/fake_tool_12345", 
            data={"param1": "value1"},
            expected_status=404, expected_error="not found"
        )
        
        # Test invalid tool parameters (FastAPI validates request body format)
        await self.run_test(
            session, "Invalid MCP tool parameters", 
            "POST", "/mcp/call/search_repository", 
            data="invalid_params",  # Not a dict
            expected_status=422  # FastAPI validation, which is acceptable
        )
        
        # Test empty tool name
        await self.run_test(
            session, "Empty MCP tool name", 
            "POST", "/mcp/call/", 
            data={"param1": "value1"},
            expected_status=404  # FastAPI route not found
        )
    
    async def test_successful_cases(self, session: aiohttp.ClientSession):
        """Test successful cases to ensure functionality works."""
        print("\n🔍 Testing Successful Cases")
        
        # Test status endpoint
        await self.run_test(
            session, "Status endpoint", 
            "GET", "/status", 
            expected_status=200
        )
        
        # Test MCP tools listing
        await self.run_test(
            session, "MCP tools listing", 
            "GET", "/mcp/tools", 
            expected_status=200
        )
        
        # Test valid repository (if exists)
        await self.run_test(
            session, "Valid repository", 
            "GET", "/repository/microsoft/vscode", 
            expected_status=200
        )
        
        # Test valid ask question (if OpenAI available)
        await self.run_test(
            session, "Valid ask question", 
            "POST", "/ask", 
            data={"repository": "microsoft/vscode", "question": "How do I install extensions?"},
            expected_status=200
        )
    
    async def run_all_tests(self):
        """Run all error handling tests."""
        print("🚀 Starting Comprehensive Error Handling Tests")
        print(f"🎯 Testing server at: {self.base_url}")
        
        # Check if server is running
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.base_url}/status") as response:
                    if response.status != 200:
                        print(f"❌ Server not responding properly: {response.status}")
                        return
                    print("✅ Server is running")
        except Exception as e:
            print(f"❌ Cannot connect to server: {e}")
            print("💡 Make sure the server is running with: python -m uvicorn github_docs_mcp.main:app --reload")
            return
        
        # Run test suites
        async with aiohttp.ClientSession() as session:
            await self.test_validation_errors(session)
            await self.test_github_api_errors(session)
            await self.test_mcp_tool_errors(session)
            await self.test_successful_cases(session)
        
        # Generate report
        self.generate_report()
    
    def generate_report(self):
        """Generate a test report."""
        print("\n" + "="*50)
        print("📊 TEST REPORT")
        print("="*50)
        
        total_tests = len(self.results)
        passed_tests = sum(1 for r in self.results if r.get("success", False))
        failed_tests = total_tests - passed_tests
        
        print(f"Total Tests: {total_tests}")
        print(f"Passed: {passed_tests} ✅")
        print(f"Failed: {failed_tests} ❌")
        print(f"Success Rate: {(passed_tests/total_tests)*100:.1f}%")
        
        if failed_tests > 0:
            print("\n❌ Failed Tests:")
            for result in self.results:
                if not result.get("success", False):
                    print(f"  - {result['test_name']}: {result.get('error', 'Assertion failed')}")
        
        print("\n💾 Detailed results saved to: test_error_handling_results.json")
        with open("test_error_handling_results.json", "w") as f:
            json.dump(self.results, f, indent=2)
        
        if failed_tests == 0:
            print("\n🎉 All tests passed! Error handling is working correctly.")
        else:
            print(f"\n⚠️  {failed_tests} test(s) failed. Check the details above.")


async def main():
    """Main test runner."""
    tester = ErrorHandlingTester()
    await tester.run_all_tests()


if __name__ == "__main__":
    asyncio.run(main())
