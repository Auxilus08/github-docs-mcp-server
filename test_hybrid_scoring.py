"""Test script for hybrid relevance scoring integration."""

import asyncio
import httpx
import json
import time


async def test_hybrid_scoring_integration():
    """Test the hybrid scoring system with the live server."""
    print("🔬 Testing Hybrid Relevance Scoring Integration")
    print("=" * 60)
    
    async with httpx.AsyncClient() as client:
        # Check server status first
        print("1. Checking server status...")
        try:
            response = await client.get("http://localhost:8000/status", timeout=10)
            if response.status_code == 200:
                status = response.json()
                print("✅ Server is running")
                
                # Check hybrid scorer status
                hybrid_stats = status.get('services', {}).get('hybrid_scorer', {})
                print(f"   Semantic model: {hybrid_stats.get('model_name', 'unknown')}")
                print(f"   TF-IDF weight: {hybrid_stats.get('tfidf_weight', 'unknown')}")
                print(f"   Semantic weight: {hybrid_stats.get('semantic_weight', 'unknown')}")
                print(f"   Initialized: {hybrid_stats.get('initialized', False)}")
                print(f"   Semantic available: {hybrid_stats.get('semantic_available', False)}")
                print(f"   Cached embeddings: {hybrid_stats.get('cached_embeddings', 0)}")
            else:
                print(f"❌ Server status check failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Server not accessible: {e}")
            return False
            
        # Test questions that should benefit from hybrid scoring
        test_cases = [
            {
                "name": "Installation Question",
                "question": "How do I install and set up this project?",
                "expected_sources": ["readme", "documentation"],
                "repository": "microsoft/vscode"
            },
            {
                "name": "API Question", 
                "question": "What are the available API methods and functions?",
                "expected_sources": ["documentation", "code"],
                "repository": "microsoft/vscode"
            },
            {
                "name": "License Question",
                "question": "What license does this project use?",
                "expected_sources": ["readme", "documentation"],
                "repository": "microsoft/vscode"
            }
        ]
        
        results = []
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n{i}. Testing: {test_case['name']}")
            print(f"   Question: {test_case['question']}")
            
            try:
                start_time = time.time()
                response = await client.post(
                    "http://localhost:8000/ask",
                    json={
                        "repository": test_case["repository"],
                        "question": test_case["question"],
                        "include_code": True,
                        "include_issues": False,
                        "max_results": 5
                    },
                    timeout=120
                )
                end_time = time.time()
                
                if response.status_code == 200:
                    data = response.json()
                    
                    print(f"   ✅ Response received in {end_time - start_time:.2f}s")
                    print(f"   Sources found: {len(data['sources'])}")
                    print(f"   Confidence: {data['confidence']:.3f}")
                    
                    # Analyze source types and scores
                    source_analysis = {}
                    for source in data['sources']:
                        source_type = source['type']
                        score = source['relevance_score']
                        if source_type not in source_analysis:
                            source_analysis[source_type] = []
                        source_analysis[source_type].append(score)
                    
                    print("   Source analysis:")
                    for source_type, scores in source_analysis.items():
                        avg_score = sum(scores) / len(scores)
                        print(f"     {source_type}: {len(scores)} sources, avg score: {avg_score:.3f}")
                    
                    # Check if expected source types are prioritized
                    top_sources = [s['type'] for s in data['sources'][:3]]
                    expected_found = any(exp in top_sources for exp in test_case['expected_sources'])
                    
                    if expected_found:
                        print("   ✅ Expected source types found in top results")
                        results.append(True)
                    else:
                        print(f"   ⚠️  Expected {test_case['expected_sources']} but got {top_sources}")
                        results.append(False)
                        
                    # Show top 3 sources with scores
                    print("   Top 3 sources:")
                    for j, source in enumerate(data['sources'][:3], 1):
                        print(f"     {j}. {source['type']} - {source['path']} (score: {source['relevance_score']:.3f})")
                        
                else:
                    print(f"   ❌ Request failed: {response.status_code}")
                    results.append(False)
                    
            except Exception as e:
                print(f"   ❌ Error: {e}")
                results.append(False)
                
        return all(results)


async def test_scoring_comparison():
    """Compare responses with and without semantic scoring."""
    print("\n🔬 Testing Scoring Comparison")
    print("=" * 60)
    
    # This test would require a way to disable semantic scoring temporarily
    # For now, we'll analyze the response quality indicators
    
    question = "How do I contribute to this project?"
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                "http://localhost:8000/ask",
                json={
                    "repository": "microsoft/vscode",
                    "question": question,
                    "include_code": False,
                    "include_issues": False,
                    "max_results": 5
                },
                timeout=60
            )
            
            if response.status_code == 200:
                data = response.json()
                
                print(f"Question: {question}")
                print(f"Sources found: {len(data['sources'])}")
                
                # Analyze source diversity and relevance
                source_types = [s['type'] for s in data['sources']]
                unique_types = len(set(source_types))
                avg_score = sum(s['relevance_score'] for s in data['sources']) / len(data['sources'])
                
                print(f"Source diversity: {unique_types} different types")
                print(f"Average relevance score: {avg_score:.3f}")
                
                # Look for contributing-related sources
                contrib_sources = [s for s in data['sources'] 
                                 if any(word in s['path'].lower() 
                                       for word in ['contributing', 'contribute', 'development'])]
                
                if contrib_sources:
                    print(f"✅ Found {len(contrib_sources)} contribution-related sources")
                    for source in contrib_sources:
                        print(f"   - {source['path']} (score: {source['relevance_score']:.3f})")
                else:
                    print("⚠️  No specific contribution sources found")
                    
                return len(contrib_sources) > 0
                
            else:
                print(f"❌ Request failed: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Error: {e}")
            return False


async def run_hybrid_scoring_tests():
    """Run all hybrid scoring tests."""
    print("🚀 Hybrid Relevance Scoring Tests")
    print("=" * 60)
    
    tests = [
        ("Hybrid Scoring Integration", test_hybrid_scoring_integration),
        ("Scoring Comparison", test_scoring_comparison),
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
        print("🎉 All hybrid scoring tests passed!")
    else:
        print("⚠️  Some tests failed - check the output above for details")
        
    print("\n" + "=" * 60)
    print("💡 HYBRID SCORING BENEFITS")
    print("=" * 60)
    print("✅ Better source selection using semantic similarity")
    print("✅ TF-IDF keyword matching for exact term relevance")
    print("✅ Source type boosting (README > docs > code > issues)")
    print("✅ Embedding caching for improved performance")
    print("✅ Fallback to TF-IDF when semantic models unavailable")


if __name__ == "__main__":
    asyncio.run(run_hybrid_scoring_tests())
