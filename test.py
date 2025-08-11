"""Production test script for GitHub Docs MCP Server."""

import asyncio
import httpx

async def test_server():
    """Quick test to verify server is working."""
    print("🧪 Testing GitHub Docs MCP Server...")
    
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
            print(f"❌ Server not accessible: {e}")
            return False
        
        # Test ask endpoint
        try:
            response = await client.post(
                "http://localhost:8000/ask",
                json={
                    "repository": "microsoft/vscode",
                    "question": "license",
                    "include_code": False,
                    "include_issues": False,
                    "max_results": 1
                },
                timeout=60
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Ask endpoint: OK ({len(data.get('sources', []))} sources)")
                return True
            else:
                print(f"❌ Ask endpoint failed: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Ask endpoint error: {e}")
            return False

if __name__ == "__main__":
    success = asyncio.run(test_server())
    if success:
        print("\n🎉 All tests passed! Server is ready.")
    else:
        print("\n❌ Tests failed. Check server status.")
