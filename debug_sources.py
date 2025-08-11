"""Debug test to see what's happening with source gathering."""

import asyncio
import httpx

async def debug_source_gathering():
    """Debug why no sources are being found."""
    print("🔍 Debug: Source gathering for license question...")
    
    # Test with a very basic question
    question_data = {
        "repository": "octocat/Hello-World",
        "question": "What is this?",  # Very generic question
        "include_code": False,
        "include_issues": False,
        "max_results": 1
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
                print(f"✅ Response received")
                print(f"Sources found: {len(data.get('sources', []))}")
                print(f"Answer: {data.get('answer', '')}")
                print(f"Confidence: {data.get('confidence', 0)}")
                
                # Show source details
                for i, source in enumerate(data.get('sources', [])):
                    print(f"Source {i+1}:")
                    print(f"  Type: {source.get('type')}")
                    print(f"  Path: {source.get('path')}")
                    print(f"  Score: {source.get('relevance_score')}")
                    print(f"  URL: {source.get('url')}")
                
                return True
            else:
                print(f"❌ HTTP Error: {response.status_code}")
                print(f"Response: {response.text}")
                return False
                
        except Exception as e:
            print(f"❌ Exception: {type(e).__name__}: {str(e)}")
            return False

async def test_microsoft_vscode():
    """Test with microsoft/vscode but simpler question."""
    print("\n🔍 Debug: Testing microsoft/vscode with simple question...")
    
    question_data = {
        "repository": "microsoft/vscode", 
        "question": "license",  # Single word
        "include_code": False,
        "include_issues": False,
        "max_results": 1
    }
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                "http://localhost:8000/ask",
                json=question_data,
                timeout=90
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Response received")
                print(f"Sources found: {len(data.get('sources', []))}")
                print(f"Answer: {data.get('answer', '')[:200]}...")
                
                # Check for license keywords in any part of response
                full_text = (data.get('answer', '') + ' ' + 
                           ' '.join([s.get('path', '') for s in data.get('sources', [])])).lower()
                
                license_words = ['license', 'mit', 'apache', 'gpl', 'bsd']
                found = [word for word in license_words if word in full_text]
                print(f"License words found: {found}")
                
                return len(found) > 0
            else:
                print(f"❌ HTTP Error: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Exception: {type(e).__name__}: {str(e)}")
            return False

if __name__ == "__main__":
    asyncio.run(debug_source_gathering())
    asyncio.run(test_microsoft_vscode())
