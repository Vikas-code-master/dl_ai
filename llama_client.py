#!/usr/bin/env python3
"""
LLaMA Client for Flask App
Python wrapper for C++/CUDA LLaMA inference engine
"""

import os
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

class LlamaClient:
    """Client for LLaMA C++/CUDA inference engine"""
    
    def __init__(self, model_path: str, tokenizer_path: str, max_seq_len: int = 2048):
        """
        Initialize LLaMA client
        
        Args:
            model_path: Path to GGUF model file
            tokenizer_path: Path to tokenizer file (SentencePiece model or vocab.json)
            max_seq_len: Maximum sequence length
        """
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.max_seq_len = max_seq_len
        self.inference_engine = None
        self._initialize()
    
    def _initialize(self):
        """Initialize the inference engine"""
        try:
            import llama_inference
            
            self.inference_engine = llama_inference.LlamaInference()
            
            if not self.inference_engine.load(self.model_path, self.tokenizer_path, self.max_seq_len):
                logger.error("Failed to load LLaMA model")
                self.inference_engine = None
                return
            
            logger.info(f"LLaMA model loaded successfully from {self.model_path}")
            
        except ImportError as e:
            logger.warning(f"llama_inference module not available: {e}")
            self.inference_engine = None
        except Exception as e:
            logger.error(f"Failed to initialize LLaMA client: {e}")
            self.inference_engine = None
    
    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7, 
                 top_k: int = 50, top_p: float = 0.9) -> str:
        """
        Generate text from prompt
        
        Args:
            prompt: Input text prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Top-p (nucleus) sampling
            
        Returns:
            Generated text
        """
        if not self.inference_engine:
            return "LLaMA inference engine not available"
        
        try:
            import llama_inference
            
            params = llama_inference.SamplingParams()
            params.temperature = temperature
            params.top_k = top_k
            params.top_p = top_p
            params.greedy = (temperature == 0.0)
            
            response = self.inference_engine.generate(prompt, params, max_tokens)
            return response
            
        except Exception as e:
            logger.error(f"Error generating text: {e}")
            return f"Error generating response: {str(e)}"
    
    def is_available(self) -> bool:
        """Check if LLaMA client is available"""
        return self.inference_engine is not None

def get_llama_client(model_path: Optional[str] = None, tokenizer_path: Optional[str] = None, 
                     max_seq_len: int = 2048) -> Optional[LlamaClient]:
    """
    Get LLaMA client instance
    
    Args:
        model_path: Path to GGUF model file (default: from environment or common location)
        tokenizer_path: Path to tokenizer file (default: from environment or common location)
        max_seq_len: Maximum sequence length
        
    Returns:
        LlamaClient instance or None if unavailable
    """
    # Try to get paths from environment
    if not model_path:
        model_path = os.getenv("LLAMA_MODEL_PATH")
    
    if not tokenizer_path:
        tokenizer_path = os.getenv("LLAMA_TOKENIZER_PATH")
    
    # Default paths (adjust based on your setup)
    if not model_path:
        # Common locations
        possible_paths = [
            "/models/llama-7b/llama-7b.gguf",
            "./models/llama-7b.gguf",
            "~/models/llama-7b.gguf",
        ]
        for path in possible_paths:
            expanded = os.path.expanduser(path)
            if os.path.exists(expanded):
                model_path = expanded
                break
    
    if not tokenizer_path:
        # Common locations
        possible_paths = [
            "/models/llama-7b/tokenizer.model",
            "./models/tokenizer.model",
            "~/models/tokenizer.model",
        ]
        for path in possible_paths:
            expanded = os.path.expanduser(path)
            if os.path.exists(expanded):
                tokenizer_path = expanded
                break
    
    if not model_path or not tokenizer_path:
        logger.warning("LLaMA model or tokenizer path not found")
        return None
    
    if not os.path.exists(model_path):
        logger.warning(f"LLaMA model file not found: {model_path}")
        return None
    
    if not os.path.exists(tokenizer_path):
        logger.warning(f"Tokenizer file not found: {tokenizer_path}")
        return None
    
    try:
        client = LlamaClient(model_path, tokenizer_path, max_seq_len)
        if client.is_available():
            return client
        else:
            return None
    except Exception as e:
        logger.error(f"Failed to create LLaMA client: {e}")
        return None

