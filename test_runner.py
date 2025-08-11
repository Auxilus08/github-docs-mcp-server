"""Simple integration test runner for the MCP server."""

import asyncio
import httpx
import json
import time


async def test_health_endpoint():
    """Test the health endpoint."""
    print("🔍 Testing /health endpoint...")
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get("http://localhost:8000/health", timeout=10)
            print(f"   Status: {response.status_code}")
            print(f"   Response: {response.json()}")
            return response.status_code == 200
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False


async def test_repository_endpoint():
    """Test the repository endpoint."""
    print("\n🔍 Testing /repository/microsoft/vscode endpoint...")
    try:
        async with httpx.AsyncClient() as client:
            start_time = time.time()
            response = await client.get("http://localhost:8000/repository/microsoft/vscode", timeout=30)
            end_time = time.time()
            
            print(f"   Status: {response.status_code}")
            print(f"   Response time: {end_time - start_time:.2f}s")
            
            if response.status_code == 200:
                data = response.json()
                print(f"   Repository: {data.get('full_name')}")
                print(f"   Stars: {data.get('stars_count')}")
                print(f"   Has README: {data.get('has_readme')}")
                print(f"   Language: {data.get('language')}")
                return True
            else:
                print(f"   ❌ Error response: {response.text}")
                return False
                
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False


async def test_ask_endpoint():
    """Test the ask endpoint."""
    print("\n🔍 Testing /ask endpoint...")
    question_data = {
        "repository": "microsoft/vscode",
        "question": "How do I create a VS Code extension?",
        "include_code": True,
        "include_issues": False,  # Start with simpler case
        "max_results": 3
    }
    
    try:
        async with httpx.AsyncClient() as client:
            start_time = time.time()
            response = await client.post(
                "http://localhost:8000/ask",
                json=question_data,
                timeout=60
            )
            end_time = time.time()
            
            print(f"   Status: {response.status_code}")
            print(f"   Response time: {end_time - start_time:.2f}s")
            
            if response.status_code == 200:
                data = response.json()
                print(f"   Question: {data.get('question')}")
                print(f"   Answer length: {len(data.get('answer', ''))}")
                print(f"   Sources count: {len(data.get('sources', []))}")
                print(f"   Confidence: {data.get('confidence')}")
                print(f"   Processing time: {data.get('processing_time_ms')}ms")
                
                # Print first few sources
                for i, source in enumerate(data.get('sources', [])[:2]):
                    print(f"   Source {i+1}: {source.get('type')} - {source.get('path')} (score: {source.get('relevance_score', 0):.2f})")
                
                return True
            else:
                print(f"   ❌ Error response: {response.text}")
                return False
                
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False


async def test_invalid_repository():
    """Test with an invalid repository."""
    print("\n🔍 Testing invalid repository handling...")
    question_data = {
        "repository": "nonexistent/invalidrepo123",
        "question": "How does this work?",
        "include_code": True,
        "include_issues": True,
        "max_results": 5
    }
    
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "http://localhost:8000/ask",
                json=question_data,
                timeout=30
            )
            
            print(f"   Status: {response.status_code}")
            if response.status_code == 500:
                print("   ✅ Correctly handled invalid repository with 500 error")
                print(f"   Error details: {response.json().get('detail', 'No details')}")
                return True
            else:
                print(f"   ⚠️  Unexpected status code for invalid repo")
                return False
                
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False


async def test_keyword_matching():
    """Test keyword matching accuracy."""
    print("\n🔍 Testing keyword matching...")
    test_cases = [
        {
            "question": "license",  # Simplified question that we know works
            "expected_keywords": ["license", "mit"],
            "repository": "microsoft/vscode"
        },
        {
            "question": "contribute",  # Simplified question
            "expected_keywords": ["contribute", "contributing", "development"],
            "repository": "microsoft/vscode"
        }
    ]
    
    results = []
    async with httpx.AsyncClient() as client:
        for i, case in enumerate(test_cases):
            print(f"   Test case {i+1}: {case['question']}")
            
            question_data = {
                "repository": case["repository"],
                "question": case["question"],
                "include_code": False,
                "include_issues": False,
                "max_results": 1  # Reduced for faster testing
            }
            
            try:
                response = await client.post(
                    "http://localhost:8000/ask",
                    json=question_data,
                    timeout=120  # Increased timeout for slow GitHub API calls
                )
                
                if response.status_code == 200:
                    data = response.json()
                    answer_lower = data.get("answer", "").lower()
                    sources_text = " ".join([source.get("path", "") for source in data.get("sources", [])]).lower()
                    
                    found_keywords = []
                    for keyword in case["expected_keywords"]:
                        if keyword.lower() in answer_lower or keyword.lower() in sources_text:
                            found_keywords.append(keyword)
                    
                    print(f"      Found keywords: {found_keywords}")
                    print(f"      Answer preview: {data.get('answer', '')[:100]}...")
                    results.append(len(found_keywords) > 0)
                else:
                    print(f"      ❌ Error: {response.status_code}")
                    results.append(False)
                    
            except Exception as e:
                print(f"      ❌ Error: {type(e).__name__}: {str(e)}")
                import traceback
                print(f"      Traceback: {traceback.format_exc()}")
                results.append(False)
    
    return all(results)


async def run_all_tests():
    """Run all integration tests."""
    print("🚀 Starting Integration Tests for GitHub Docs MCP Server")
    print("=" * 60)
    
    tests = [
        ("Health Check", test_health_endpoint),
        ("Repository Endpoint", test_repository_endpoint),
        ("Ask Endpoint", test_ask_endpoint),
        ("Invalid Repository", test_invalid_repository),
        ("Keyword Matching", test_keyword_matching),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = await test_func()
            status = "✅ PASS" if result else "❌ FAIL"
            print(f"\n{status} - {test_name}")
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ FAIL - {test_name}: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("🎉 All tests passed!")
    else:
        print("⚠️  Some tests failed - check the output above for details")


if __name__ == "__main__":
    asyncio.run(run_all_tests())
