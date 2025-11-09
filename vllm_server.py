#!/usr/bin/env python3
"""
vLLM Server for Mistral AI Chat
High-performance inference server using vLLM
"""

import os
import asyncio
from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Request/Response models
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    stream: Optional[bool] = False

class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[dict]
    usage: dict

class VLLMChatServer:
    def __init__(self, model_name: str = "mistralai/Mistral-7B-Instruct-v0.1"):
        self.model_name = model_name
        self.engine = None
        self.model = None
        
    async def initialize_engine(self):
        """Initialize the vLLM engine"""
        try:
            logger.info(f"Initializing vLLM engine with model: {self.model_name}")
            
            # For CPU-only inference (since we don't have GPU)
            engine_args = AsyncEngineArgs(
                model=self.model_name,
                trust_remote_code=True,
                dtype="float16",  # Use float16 for better performance
                max_model_len=4096,
                gpu_memory_utilization=0.8,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                worker_use_ray=False,  # Disable Ray for simpler setup
                engine_use_ray=False,
                disable_log_requests=True,
                max_num_seqs=256,
                max_num_batched_tokens=8192,
                enforce_eager=True,  # Use eager mode for better compatibility
            )
            
            self.engine = AsyncLLMEngine.from_engine_args(engine_args)
            logger.info("vLLM engine initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize vLLM engine: {e}")
            # Fallback to CPU-only mode
            try:
                logger.info("Trying CPU-only mode...")
                engine_args = AsyncEngineArgs(
                    model=self.model_name,
                    trust_remote_code=True,
                    dtype="float32",  # Use float32 for CPU
                    max_model_len=2048,
                    gpu_memory_utilization=0.0,
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                    worker_use_ray=False,
                    engine_use_ray=False,
                    disable_log_requests=True,
                    max_num_seqs=64,
                    max_num_batched_tokens=2048,
                    enforce_eager=True,
                )
                self.engine = AsyncLLMEngine.from_engine_args(engine_args)
                logger.info("vLLM engine initialized in CPU-only mode")
            except Exception as e2:
                logger.error(f"Failed to initialize vLLM engine in CPU mode: {e2}")
                raise e2

    async def generate_response(self, messages: List[ChatMessage], **kwargs) -> str:
        """Generate response using vLLM"""
        if not self.engine:
            raise HTTPException(status_code=500, detail="Engine not initialized")
        
        try:
            # Convert messages to prompt format
            prompt = self._format_messages(messages)
            
            # Create sampling parameters
            sampling_params = SamplingParams(
                temperature=kwargs.get('temperature', 0.7),
                top_p=kwargs.get('top_p', 0.9),
                max_tokens=kwargs.get('max_tokens', 512),
                stop=["</s>", "[INST]", "[/INST]"]
            )
            
            # Generate response
            request_id = f"req_{int(time.time() * 1000)}"
            results_generator = self.engine.generate(prompt, sampling_params, request_id)
            
            # Get the result
            async for request_output in results_generator:
                if request_output.finished:
                    return request_output.outputs[0].text.strip()
            
            return "No response generated"
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise HTTPException(status_code=500, detail=f"Generation error: {str(e)}")

    def _format_messages(self, messages: List[ChatMessage]) -> str:
        """Format messages for Mistral model"""
        formatted_prompt = ""
        
        for message in messages:
            if message.role == "system":
                formatted_prompt += f"<s>[INST] {message.content} [/INST]"
            elif message.role == "user":
                formatted_prompt += f"<s>[INST] {message.content} [/INST]"
            elif message.role == "assistant":
                formatted_prompt += f" {message.content}</s>"
        
        # Add assistant prompt if not present
        if not formatted_prompt.endswith("[/INST]"):
            formatted_prompt += " [INST]"
        
        return formatted_prompt

# Initialize FastAPI app
app = FastAPI(title="vLLM Mistral Chat Server", version="1.0.0")

# Global server instance
vllm_server = VLLMChatServer()

@app.on_event("startup")
async def startup_event():
    """Initialize the vLLM engine on startup"""
    await vllm_server.initialize_engine()

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "vLLM Mistral Chat Server",
        "model": vllm_server.model_name,
        "engine_ready": vllm_server.engine is not None
    }

@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(request: ChatRequest):
    """Chat completions endpoint compatible with OpenAI API"""
    try:
        # Generate response
        response_text = await vllm_server.generate_response(
            request.messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p
        )
        
        # Format response
        response = ChatResponse(
            id=f"chatcmpl-{int(time.time() * 1000)}",
            created=int(time.time()),
            model=vllm_server.model_name,
            choices=[{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": response_text
                },
                "finish_reason": "stop"
            }],
            usage={
                "prompt_tokens": 0,  # vLLM doesn't provide exact token counts easily
                "completion_tokens": 0,
                "total_tokens": 0
            }
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Error in chat completions: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def simple_chat(request: dict):
    """Simple chat endpoint for Flask app integration"""
    try:
        message = request.get("message", "")
        if not message:
            raise HTTPException(status_code=400, detail="Message is required")
        
        # Create message format
        messages = [ChatMessage(role="user", content=message)]
        
        # Generate response
        response_text = await vllm_server.generate_response(messages)
        
        return {"response": response_text}
        
    except Exception as e:
        logger.error(f"Error in simple chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Run the server
    uvicorn.run(
        "vllm_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        log_level="info"
    )
