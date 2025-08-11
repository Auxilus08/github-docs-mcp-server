"""Simple validation script to check OpenAI integration."""

import sys
import os

def check_imports():
    """Check if all required imports work."""
    print("🔍 Checking imports...")
    
    try:
        import openai
        print("✅ OpenAI package available")
        print(f"   Version: {openai.__version__}")
    except ImportError as e:
        print(f"❌ OpenAI import failed: {e}")
        return False
        
    try:
        from openai import AsyncOpenAI
        print("✅ AsyncOpenAI import successful")
    except ImportError as e:
        print(f"❌ AsyncOpenAI import failed: {e}")
        return False
        
    try:
        from src.github_docs_mcp.openai_service import OpenAIService
        print("✅ OpenAIService import successful")
    except ImportError as e:
        print(f"❌ OpenAIService import failed: {e}")
        return False
        
    return True

def check_config():
    """Check configuration."""
    print("\n🔧 Checking configuration...")
    
    try:
        from src.github_docs_mcp.config import settings
        print("✅ Settings loaded")
        
        # Check if OpenAI key is configured
        if settings.openai_api_key:
            print("✅ OpenAI API key is configured")
            # Don't print the actual key for security
            print(f"   Key starts with: {settings.openai_api_key[:10]}...")
        else:
            print("⚠️  OpenAI API key not configured (will use fallback)")
            
        print(f"   Model: {settings.openai_model}")
        print(f"   Max tokens: {settings.openai_max_tokens}")
        print(f"   Temperature: {settings.openai_temperature}")
        
        return True
    except Exception as e:
        print(f"❌ Config check failed: {e}")
        return False

def check_service_creation():
    """Check if OpenAI service can be created."""
    print("\n🤖 Testing OpenAI service creation...")
    
    try:
        from src.github_docs_mcp.openai_service import OpenAIService
        service = OpenAIService()
        print("✅ OpenAI service created successfully")
        
        # Test availability check
        available = service.is_available()
        print(f"   Available before init: {available}")
        
        return True
    except Exception as e:
        print(f"❌ Service creation failed: {e}")
        return False

def main():
    """Run all validation checks."""
    print("🚀 OpenAI Integration Validation")
    print("=" * 40)
    
    checks = [
        ("Import Check", check_imports),
        ("Configuration Check", check_config),
        ("Service Creation Check", check_service_creation),
    ]
    
    results = []
    for check_name, check_func in checks:
        try:
            result = check_func()
            results.append((check_name, result))
        except Exception as e:
            print(f"❌ {check_name} failed with exception: {e}")
            results.append((check_name, False))
    
    print("\n" + "=" * 40)
    print("📊 VALIDATION SUMMARY")
    print("=" * 40)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for check_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {check_name}")
    
    print(f"\nOverall: {passed}/{total} checks passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("\n🎉 All validation checks passed!")
        print("✅ OpenAI integration is ready to use")
    else:
        print("\n⚠️  Some validation checks failed")
        print("❌ Please fix the issues before using OpenAI features")
        
    print("\n💡 To use OpenAI features:")
    print("1. Set OPENAI_API_KEY in your .env file")
    print("2. Restart the server")
    print("3. Test with /ask endpoint")

if __name__ == "__main__":
    main()
