from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
import os
import uuid
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Generate a random secret key

# Enable CORS for all routes
CORS(app)

# Import vLLM client
try:
    from vllm_client import get_vllm_client
    VLLM_AVAILABLE = True
    logger.info("vLLM client imported successfully")
except ImportError as e:
    logger.warning(f"vLLM client not available: {e}")
    VLLM_AVAILABLE = False

# Import LangChain Mistral
try:
    from langchain_mistralai import ChatMistralAI
    LANGCHAIN_AVAILABLE = True
    logger.info("LangChain Mistral imported successfully")
except ImportError as e:
    logger.warning(f"LangChain Mistral not available: {e}")
    LANGCHAIN_AVAILABLE = False

# Import LLaMA client
try:
    from llama_client import get_llama_client
    LLAMA_AVAILABLE = True
    logger.info("LLaMA client imported successfully")
except ImportError as e:
    logger.warning(f"LLaMA client not available: {e}")
    LLAMA_AVAILABLE = False

# Global AI client
ai_client = None

def initialize_ai_client():
    """Initialize the AI client (priority: LangChain Mistral -> LLaMA -> vLLM)"""
    global ai_client
    
    # Try LangChain Mistral first for better conversational responses
    if LANGCHAIN_AVAILABLE:
        try:
            api_key = os.getenv("MISTRAL_API_KEY", "oUL7wctie8zg8HKNoIRv5sa1tYqzvm9L")
            
            if not api_key or api_key == "your_api_key_here":
                logger.error("Invalid or missing Mistral API key")
            else:
                ai_client = ChatMistralAI(model="mistral-small", mistral_api_key=api_key)
                logger.info("LangChain Mistral client initialized successfully")
                return True
        except Exception as e:
            logger.warning(f"Failed to initialize LangChain client: {e}")
    
    # Try LLaMA client (C++/CUDA inference engine)
    if LLAMA_AVAILABLE:
        try:
            llama_client = get_llama_client()
            if llama_client and llama_client.is_available():
                ai_client = llama_client
                logger.info("LLaMA client initialized successfully")
                return True
        except Exception as e:
            logger.warning(f"Failed to initialize LLaMA client: {e}")
    
    # Fallback to vLLM if others fail
    if VLLM_AVAILABLE:
        try:
            # Try to initialize vLLM client
            ai_client = get_vllm_client(use_local=True, model_name="microsoft/DialoGPT-medium")
            if ai_client:
                logger.info("vLLM client initialized successfully")
                return True
        except Exception as e:
            logger.warning(f"Failed to initialize vLLM client: {e}")
    
    logger.error("No AI client available")
    return False

def get_ai_response(message: str) -> str:
    """Get AI response using available client"""
    global ai_client
    
    if not ai_client:
        return "AI service not available. Please check the configuration."
    
    try:
        if LANGCHAIN_AVAILABLE and hasattr(ai_client, 'invoke'):
            # LangChain client - use invoke method
            response = ai_client.invoke(message)
            return response.content if hasattr(response, 'content') else str(response)
        elif LLAMA_AVAILABLE and hasattr(ai_client, 'generate'):
            # LLaMA client - use generate method
            response = ai_client.generate(message, max_tokens=512, temperature=0.7, top_k=50, top_p=0.9)
            return response
        elif VLLM_AVAILABLE and hasattr(ai_client, 'generate'):
            # vLLM client - format as conversational prompt
            conversation_prompt = f"Human: {message}\nAssistant:"
            response = ai_client.generate(conversation_prompt)
            # Clean up the response to remove any extra text
            if "Assistant:" in response:
                response = response.split("Assistant:")[-1].strip()
            return response
        else:
            return "Unknown AI client type"
    except Exception as e:
        logger.error(f"Error getting AI response: {e}")
        return f"Error generating response: {str(e)}"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({'error': 'Please enter a message'}), 400
        
        # Get AI response
        response = get_ai_response(user_message)
        
        # Store conversation in session
        if 'conversation' not in session:
            session['conversation'] = []
        
        conversation_entry = {
            'id': str(uuid.uuid4()),
            'timestamp': datetime.now().isoformat(),
            'user_message': user_message,
            'ai_response': response
        }
        
        session['conversation'].append(conversation_entry)
        session.modified = True
        
        return jsonify({
            'response': response,
            'conversation_id': conversation_entry['id']
        })
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        return jsonify({'error': f'An error occurred: {str(e)}'}), 500

@app.route('/conversation', methods=['GET'])
def get_conversation():
    return jsonify(session.get('conversation', []))

@app.route('/clear', methods=['POST'])
def clear_conversation():
    session['conversation'] = []
    session.modified = True
    return jsonify({'message': 'Conversation cleared'})

@app.route('/health')
def health():
    global ai_client
    
    status = {
        'status': 'healthy',
        'service': 'Mistral AI Chat with vLLM/LLaMA',
        'vllm_available': VLLM_AVAILABLE,
        'llama_available': LLAMA_AVAILABLE,
        'langchain_available': LANGCHAIN_AVAILABLE,
        'ai_client_ready': ai_client is not None
    }
    
    if ai_client:
        if LANGCHAIN_AVAILABLE and hasattr(ai_client, 'invoke'):
            status['client_type'] = 'LangChain'
        elif LLAMA_AVAILABLE and hasattr(ai_client, 'generate'):
            status['client_type'] = 'LLaMA'
        elif VLLM_AVAILABLE and hasattr(ai_client, 'generate'):
            status['client_type'] = 'vLLM'
        else:
            status['client_type'] = 'Unknown'
    
    return jsonify(status)

# Initialize AI client on startup
if __name__ == '__main__':
    logger.info("Initializing AI client...")
    if initialize_ai_client():
        logger.info("AI client initialized successfully")
    else:
        logger.warning("AI client initialization failed")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
