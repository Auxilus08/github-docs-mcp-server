"""Fast keyword test that uses a smaller, simpler repository."""

import asyncio
import httpx

async def test_fast_keyword_matching():
    """Test keyword matching with a smaller repository for faster results."""
    print("🔍 Testing fast keyword matching...")
    
    # Use a smaller repository that should respond faster
    test_cases = [
        {
            "question": "What is the license?",
            "expected_keywords": ["license", "mit", "apache"],
            "repository": "octocat/Hello-World"  # Smaller test repo
        }
    ]
    
    async with httpx.AsyncClient() as client:
        for i, case in enumerate(test_cases):
            print(f"   Test case {i+1}: {case['question']}")
            
            question_data = {
                "repository": case["repository"],
                "question": case["question"],
                "include_code": False,
                "include_issues": False,
                "max_results": 1  # Limit to 1 result for speed
            }
            
            try:
                response = await client.post(
                    "http://localhost:8000/ask",
                    json=question_data,
                    timeout=60
                )
                
                if response.status_code == 200:
                    data = response.json()
                    answer_lower = data.get("answer", "").lower()
                    sources_text = " ".join([source.get("path", "") for source in data.get("sources", [])]).lower()
                    
                    found_keywords = []
                    for keyword in case["expected_keywords"]:
                        if keyword.lower() in answer_lower or keyword.lower() in sources_text:
                            found_keywords.append(keyword)
                    
                    print(f"      ✅ Success!")
                    print(f"      Sources: {len(data.get('sources', []))}")
                    print(f"      Found keywords: {found_keywords}")
                    print(f"      Answer: {data.get('answer', '')[:150]}...")
                    
                    if len(found_keywords) > 0:
                        print(f"      ✅ Keyword test PASSED")
                        return True
                    else:
                        print(f"      ❌ Keyword test FAILED - no keywords found")
                        return False
                        
                else:
                    print(f"      ❌ HTTP Error: {response.status_code}")
                    print(f"      Response: {response.text}")
                    return False
                    
            except Exception as e:
                print(f"      ❌ Exception: {type(e).__name__}: {str(e)}")
                return False

if __name__ == "__main__":
    result = asyncio.run(test_fast_keyword_matching())
    if result:
        print("\n✅ Fast keyword test PASSED!")
    else:
        print("\n❌ Fast keyword test FAILED!")
