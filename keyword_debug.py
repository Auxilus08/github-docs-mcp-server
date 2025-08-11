"""Focused test to debug keyword matching issue."""

import requests
import json


def test_license_question():
    """Test license question and show detailed output."""
    print("🔍 Testing: 'What is the license?'")
    print("=" * 50)
    
    response = requests.post('http://localhost:8000/ask', json={
        'repository': 'microsoft/vscode',
        'question': 'What is the license?',
        'include_code': False,
        'include_issues': False,
        'max_results': 3
    }, timeout=30)
    
    if response.status_code == 200:
        data = response.json()
        
        print(f"Question: {data['question']}")
        print(f"Sources found: {len(data['sources'])}")
        print(f"Confidence: {data['confidence']}")
        print()
        
        # Show sources
        for i, source in enumerate(data['sources']):
            print(f"Source {i+1}: {source['type']} - {source['path']} (score: {source['relevance_score']:.3f})")
        print()
        
        # Show answer
        print("FULL ANSWER:")
        print("-" * 30)
        print(data['answer'])
        print("-" * 30)
        print()
        
        # Test keyword detection
        answer_lower = data['answer'].lower()
        sources_text = ' '.join([s['path'] for s in data['sources']]).lower()
        
        expected_keywords = ['license', 'mit']
        found_keywords = []
        
        for keyword in expected_keywords:
            in_answer = keyword in answer_lower
            in_sources = keyword in sources_text
            if in_answer or in_sources:
                found_keywords.append(keyword)
            print(f"Keyword '{keyword}': in_answer={in_answer}, in_sources={in_sources}")
        
        print(f"\nFound keywords: {found_keywords}")
        print(f"Test would PASS: {len(found_keywords) > 0}")
        
    else:
        print(f"ERROR: {response.status_code} - {response.text}")


def test_contribute_question():
    """Test contribute question and show detailed output."""
    print("\n\n🔍 Testing: 'How to contribute?'")
    print("=" * 50)
    
    response = requests.post('http://localhost:8000/ask', json={
        'repository': 'microsoft/vscode',
        'question': 'How to contribute?',
        'include_code': False,
        'include_issues': False,
        'max_results': 3
    }, timeout=30)
    
    if response.status_code == 200:
        data = response.json()
        
        print(f"Question: {data['question']}")
        print(f"Sources found: {len(data['sources'])}")
        print(f"Confidence: {data['confidence']}")
        print()
        
        # Show sources
        for i, source in enumerate(data['sources']):
            print(f"Source {i+1}: {source['type']} - {source['path']} (score: {source['relevance_score']:.3f})")
        print()
        
        # Show answer
        print("FULL ANSWER:")
        print("-" * 30)
        print(data['answer'])
        print("-" * 30)
        print()
        
        # Test keyword detection
        answer_lower = data['answer'].lower()
        sources_text = ' '.join([s['path'] for s in data['sources']]).lower()
        
        expected_keywords = ['contribute', 'contributing', 'development']
        found_keywords = []
        
        for keyword in expected_keywords:
            in_answer = keyword in answer_lower
            in_sources = keyword in sources_text
            if in_answer or in_sources:
                found_keywords.append(keyword)
            print(f"Keyword '{keyword}': in_answer={in_answer}, in_sources={in_sources}")
        
        print(f"\nFound keywords: {found_keywords}")
        print(f"Test would PASS: {len(found_keywords) > 0}")
        
    else:
        print(f"ERROR: {response.status_code} - {response.text}")


if __name__ == "__main__":
    test_license_question()
    test_contribute_question()
    
    print("\n" + "=" * 60)
    print("SUMMARY:")
    print("If both tests show 'Test would PASS: True', then the")
    print("keyword matching test should pass. If not, we need to")
    print("investigate why the expected keywords are missing.")
