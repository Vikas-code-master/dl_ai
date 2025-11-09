#!/usr/bin/env python3
"""
vLLM Client for Mistral AI Chat
Simplified vLLM integration for local inference
"""

import os
import time
import logging
from typing import Optional, List, Dict, Any
import requests
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VLLMClient:
    """Client for interacting with vLLM server"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        self.session.timeout = 30
        
    def health_check(self) -> bool:
        """Check if vLLM server is healthy"""
        try:
            response = self.session.get(f"{self.base_url}/health")
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
    
    def chat(self, message: str, **kwargs) -> str:
        """Send a chat message and get response"""
        try:
            payload = {
                "message": message,
                **kwargs
            }
            
            response = self.session.post(
                f"{self.base_url}/chat",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                data = response.json()
                return data.get("response", "No response received")
            else:
                logger.error(f"Chat request failed: {response.status_code} - {response.text}")
                return f"Error: {response.status_code}"
                
        except Exception as e:
            logger.error(f"Chat request error: {e}")
            return f"Error: {str(e)}"
    
    def chat_completions(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        """OpenAI-compatible chat completions"""
        try:
            payload = {
                "messages": messages,
                "max_tokens": kwargs.get("max_tokens", 512),
                "temperature": kwargs.get("temperature", 0.7),
                "top_p": kwargs.get("top_p", 0.9),
                "stream": kwargs.get("stream", False)
            }
            
            response = self.session.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                logger.error(f"Chat completions failed: {response.status_code} - {response.text}")
                return {"error": f"Request failed: {response.status_code}"}
                
        except Exception as e:
            logger.error(f"Chat completions error: {e}")
            return {"error": str(e)}

class LocalVLLMInference:
    """Local vLLM inference without server (for testing)"""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-medium"):
        self.model_name = model_name
        self.engine = None
        self._initialize_engine()
    
    def _initialize_engine(self):
        """Initialize vLLM engine locally"""
        try:
            from vllm import LLM, SamplingParams
            
            logger.info(f"Initializing local vLLM with model: {self.model_name}")
            
            # Try CPU-only mode first
            try:
                self.engine = LLM(
                    model=self.model_name,
                    trust_remote_code=True,
                    dtype="float32",  # Use float32 for CPU
                    max_model_len=512,  # Smaller model length
                    gpu_memory_utilization=0.0,  # No GPU usage
                    enforce_eager=True,
                    device="cpu"  # Force CPU usage
                )
                logger.info("Local vLLM engine initialized in CPU mode")
            except Exception as cpu_error:
                logger.warning(f"CPU mode failed: {cpu_error}")
                # Try GPU mode with lower memory usage
                self.engine = LLM(
                    model=self.model_name,
                    trust_remote_code=True,
                    dtype="float16",
                    max_model_len=256,  # Very small model length
                    gpu_memory_utilization=0.1,  # Very low GPU usage
                    enforce_eager=True
                )
                logger.info("Local vLLM engine initialized in GPU mode with low memory")
            
        except Exception as e:
            logger.error(f"Failed to initialize local vLLM: {e}")
            self.engine = None
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response using local vLLM"""
        if not self.engine:
            return "vLLM engine not available. Please check your setup."
        
        try:
            from vllm import SamplingParams
            
            logger.info(f"Generating response for prompt: {prompt[:50]}...")
            
            sampling_params = SamplingParams(
                temperature=kwargs.get("temperature", 0.7),
                top_p=kwargs.get("top_p", 0.9),
                max_tokens=kwargs.get("max_tokens", 256),
                stop=["</s>", "\n\n"]
            )
            
            outputs = self.engine.generate([prompt], sampling_params)
            
            if outputs and len(outputs) > 0 and outputs[0].outputs and len(outputs[0].outputs) > 0:
                response_text = outputs[0].outputs[0].text.strip()
                logger.info(f"Generated response: {response_text[:100]}...")
                return response_text
            else:
                logger.error("No output generated from vLLM")
                return "No response generated"
            
        except Exception as e:
            logger.error(f"Local generation error: {e}")
            return f"Generation error: {str(e)}"

# Fallback implementation using transformers
class TransformersFallback:
    """Fallback to transformers library if vLLM is not available"""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-medium"):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize transformers model"""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            
            logger.info(f"Initializing transformers model: {self.model_name}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            
            # Add padding token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info("Transformers model initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize transformers model: {e}")
            self.model = None
            self.tokenizer = None
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response using transformers"""
        if not self.model or not self.tokenizer:
            return "Model not available. Please check your setup."
        
        try:
            import torch
            
            # Tokenize input
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")
            
            # Move inputs to the same device as the model
            device = next(self.model.parameters()).device
            inputs = inputs.to(device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=inputs.shape[1] + kwargs.get("max_tokens", 256),
                    temperature=kwargs.get("temperature", 0.7),
                    top_p=kwargs.get("top_p", 0.9),
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode response
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Remove the input prompt from response
            if response.startswith(prompt):
                response = response[len(prompt):].strip()
            
            return response
            
        except Exception as e:
            logger.error(f"Transformers generation error: {e}")
            return f"Generation error: {str(e)}"

def get_vllm_client(use_local: bool = True, model_name: str = "microsoft/DialoGPT-medium"):
    """Get appropriate vLLM client based on availability"""
    
    if use_local:
        try:
            # Try local vLLM first
            return LocalVLLMInference(model_name)
        except Exception as e:
            logger.warning(f"Local vLLM not available: {e}")
            
            # Fallback to transformers
            try:
                return TransformersFallback(model_name)
            except Exception as e2:
                logger.error(f"Transformers fallback failed: {e2}")
                return None
    else:
        # Use server client
        client = VLLMClient()
        if client.health_check():
            return client
        else:
            logger.error("vLLM server not available")
            return None

if __name__ == "__main__":
    # Test the client
    client = get_vllm_client(use_local=True)
    
    if client:
        print("Testing vLLM client...")
        response = client.generate("Hello, how are you?")
        print(f"Response: {response}")
    else:
        print("No vLLM client available")
