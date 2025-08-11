"""Simple test to check keyword matching."""

import requests
import time

def test_health():
    """Test server health first."""
    try:
        response = requests.get('http://localhost:8000/health', timeout=5)
        print(f"Health check: {response.status_code}")
        if response.status_code == 200:
            print("✅ Server is running")
            return True
        else:
            print("❌ Server health check failed")
            return False
    except Exception as e:
        print(f"❌ Server not accessible: {e}")
        return False

def test_simple_question():
    """Test a simple question with shorter timeout."""
    print("\n🔍 Testing: 'What is the license?' (simple)")
    
    try:
        response = requests.post('http://localhost:8000/ask', json={
            'repository': 'microsoft/vscode',
            'question': 'What is the license?',
            'include_code': False,
            'include_issues': False,
            'max_results': 2  # Fewer results for faster response
        }, timeout=60)  # Longer timeout
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Request successful")
            print(f"Sources found: {len(data['sources'])}")
            print(f"Answer length: {len(data['answer'])} characters")
            
            # Check for license keywords
            answer_lower = data['answer'].lower()
            license_keywords = ['license', 'mit', 'apache', 'gpl']
            found = [kw for kw in license_keywords if kw in answer_lower]
            
            print(f"License keywords found: {found}")
            
            if found:
                print("✅ Keyword test would PASS")
            else:
                print("❌ Keyword test would FAIL")
                print("Answer preview:", data['answer'][:200] + "...")
                
        else:
            print(f"❌ Request failed: {response.status_code}")
            print(f"Error: {response.text}")
            
    except requests.exceptions.Timeout:
        print("❌ Request timed out - server may be processing slowly")
    except Exception as e:
        print(f"❌ Request failed: {e}")

if __name__ == "__main__":
    if test_health():
        time.sleep(1)  # Give server a moment
        test_simple_question()
    else:
        print("Cannot run tests - server not accessible")
