"""Test script to verify OpenAI integration with the /ask endpoint."""

import asyncio
import httpx
import json
import time


async def test_health_and_status():
    """Test health and status endpoints."""
    print("🔍 Testing health and service status...")
    
    async with httpx.AsyncClient() as client:
        # Test health endpoint
        try:
            response = await client.get("http://localhost:8000/health", timeout=10)
            if response.status_code == 200:
                print("✅ Health check: OK")
            else:
                print(f"❌ Health check failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Health check error: {e}")
            return False
            
        # Test status endpoint
        try:
            response = await client.get("http://localhost:8000/status", timeout=10)
            if response.status_code == 200:
                status = response.json()
                print("✅ Status endpoint: OK")
                print(f"   Server: {status['server']['status']}")
                
                services = status.get('services', {})
                openai_status = services.get('openai_service', {})
                print(f"   OpenAI: {openai_status.get('status', 'unknown')}")
                
                if openai_status.get('features', {}).get('ai_answers', False):
                    print("   🤖 AI-powered answers: ENABLED")
                else:
                    print("   📝 AI-powered answers: DISABLED (using fallback)")
                    
                return True
            else:
                print(f"❌ Status check failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Status check error: {e}")
            return False


async def test_openai_integration():
    """Test OpenAI integration with a simple question."""
    print("\n🤖 Testing OpenAI integration...")
    
    question_data = {
        "repository": "microsoft/vscode",
        "question": "What is the license for this project?",
        "include_code": False,
        "include_issues": False,
        "max_results": 3
    }
    
    async with httpx.AsyncClient() as client:
        try:
            start_time = time.time()
            response = await client.post(
                "http://localhost:8000/ask",
                json=question_data,
                timeout=120  # Longer timeout for AI processing
            )
            end_time = time.time()
            
            print(f"   Response time: {end_time - start_time:.2f}s")
            
            if response.status_code == 200:
                data = response.json()
                
                print("✅ Request successful")
                print(f"   Question: {data['question']}")
                print(f"   Sources found: {len(data['sources'])}")
                print(f"   Confidence: {data['confidence']}")
                print(f"   Processing time: {data['processing_time_ms']}ms")
                
                # Check answer quality indicators
                answer = data['answer']
                print(f"   Answer length: {len(answer)} characters")
                
                # Look for AI-generated formatting
                ai_indicators = [
                    '##' in answer,  # Markdown headers
                    '**' in answer,  # Bold text
                    '[' in answer and ']' in answer,  # Links
                    'Sources' in answer,  # Source section
                    len(answer) > 500  # Substantial answer
                ]
                
                ai_score = sum(ai_indicators)
                print(f"   AI formatting score: {ai_score}/5")
                
                if ai_score >= 3:
                    print("   🤖 Likely AI-generated response")
                else:
                    print("   📝 Likely fallback template response")
                
                # Show answer preview
                print(f"\n   Answer preview:")
                print(f"   {'-' * 50}")
                preview = answer[:300] + "..." if len(answer) > 300 else answer
                print(f"   {preview}")
                print(f"   {'-' * 50}")
                
                # Show sources
                print(f"\n   Sources:")
                for i, source in enumerate(data['sources'][:3], 1):
                    print(f"     {i}. {source['type']} - {source['path']} (score: {source['relevance_score']:.2f})")
                
                return True
                
            else:
                print(f"❌ Request failed: {response.status_code}")
                print(f"   Error: {response.text}")
                return False
                
        except Exception as e:
            print(f"❌ Request error: {e}")
            return False


async def test_fallback_behavior():
    """Test fallback behavior when OpenAI might not be available."""
    print("\n🔄 Testing fallback behavior...")
    
    question_data = {
        "repository": "octocat/Hello-World",  # Smaller repo for faster testing
        "question": "What is this repository about?",
        "include_code": False,
        "include_issues": False,
        "max_results": 2
    }
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                "http://localhost:8000/ask",
                json=question_data,
                timeout=60
            )
            
            if response.status_code == 200:
                data = response.json()
                print("✅ Fallback test successful")
                print(f"   Answer length: {len(data['answer'])} characters")
                print(f"   Sources: {len(data['sources'])}")
                
                return True
            else:
                print(f"❌ Fallback test failed: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Fallback test error: {e}")
            return False


async def run_openai_tests():
    """Run all OpenAI integration tests."""
    print("🚀 Testing OpenAI Integration for GitHub Docs MCP Server")
    print("=" * 60)
    
    tests = [
        ("Health & Status Check", test_health_and_status),
        ("OpenAI Integration", test_openai_integration),
        ("Fallback Behavior", test_fallback_behavior),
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
        print("🎉 All OpenAI integration tests passed!")
    else:
        print("⚠️  Some tests failed - check the output above for details")
        
    print("\n" + "=" * 60)
    print("💡 NEXT STEPS")
    print("=" * 60)
    print("1. Ensure OPENAI_API_KEY is set in your .env file")
    print("2. Check server logs for any OpenAI API errors")
    print("3. Verify your OpenAI API key has sufficient credits")
    print("4. Test with different question types to verify AI responses")


if __name__ == "__main__":
    asyncio.run(run_openai_tests())
