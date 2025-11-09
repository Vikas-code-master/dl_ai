#!/usr/bin/env python3
"""
Test script for AI client functionality
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from vllm_client import get_vllm_client, TransformersFallback
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_transformers_fallback():
    """Test the transformers fallback directly"""
    print("Testing Transformers Fallback...")
    
    try:
        # Use a very small model for testing
        client = TransformersFallback("microsoft/DialoGPT-small")
        
        if client.model and client.tokenizer:
            print("✅ Transformers model loaded successfully")
            
            # Test generation
            response = client.generate("Hello, how are you?", max_tokens=50)
            print(f"Response: {response}")
            return True
        else:
            print("❌ Transformers model failed to load")
            return False
            
    except Exception as e:
        print(f"❌ Transformers fallback error: {e}")
        return False

def test_vllm_client():
    """Test the vLLM client with fallback"""
    print("Testing vLLM Client with Fallback...")
    
    try:
        # Try to get a client (will fallback to transformers if vLLM fails)
        client = get_vllm_client(use_local=True, model_name="microsoft/DialoGPT-small")
        
        if client:
            print("✅ AI client initialized successfully")
            print(f"Client type: {type(client).__name__}")
            
            # Test generation
            response = client.generate("Hello, how are you?", max_tokens=50)
            print(f"Response: {response}")
            return True
        else:
            print("❌ No AI client available")
            return False
            
    except Exception as e:
        print(f"❌ vLLM client error: {e}")
        return False

def main():
    """Run all tests"""
    print("🤖 Testing AI Client Functionality\n")
    
    # Test 1: Transformers fallback
    print("=" * 50)
    transformers_ok = test_transformers_fallback()
    
    print("\n" + "=" * 50)
    
    # Test 2: vLLM client with fallback
    vllm_ok = test_vllm_client()
    
    print("\n" + "=" * 50)
    print("📊 Test Results:")
    print(f"Transformers Fallback: {'✅ PASS' if transformers_ok else '❌ FAIL'}")
    print(f"vLLM Client: {'✅ PASS' if vllm_ok else '❌ FAIL'}")
    
    if transformers_ok or vllm_ok:
        print("\n🎉 At least one AI client is working!")
        return True
    else:
        print("\n💥 All AI clients failed!")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
