from flask import Flask, render_template, request, jsonify, session
import os
import uuid
from datetime import datetime
import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Generate a random secret key

# Global model variables
model = None
tokenizer = None
device = "cuda" if torch.cuda.is_available() else "cpu"

def initialize_model():
    """Initialize the Hugging Face model"""
    global model, tokenizer
    
    model_name = "mistralai/Mistral-7B-Instruct-v0.3"
    access_token = os.getenv("HUGGINGFACE_TOKEN", "")
    
    try:
        logger.info(f"Loading model {model_name} on device {device}")
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            token=access_token,
            trust_remote_code=True
        )
        
        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            token=access_token,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True
        )
        
        if device == "cpu":
            model = model.to(device)
            
        logger.info("Model loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False

def get_ai_response(message: str) -> str:
    """Get AI response using the loaded model"""
    global model, tokenizer
    
    if not model or not tokenizer:
        return "Model not loaded. Please check the logs."
    
    try:
        # Format the prompt for Mistral Instruct
        prompt = f"<s>[INST] {message} [/INST]"
        
        # Tokenize input
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the generated part (remove the input prompt)
        response = response[len(prompt):].strip()
        
        return response if response else "I couldn't generate a response. Please try again."
        
    except Exception as e:
        logger.error(f"Error generating response: {e}")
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
    status = {
        'status': 'healthy' if model and tokenizer else 'unhealthy',
        'service': 'Mistral-7B Chat with Hugging Face Transformers',
        'model_loaded': model is not None,
        'tokenizer_loaded': tokenizer is not None,
        'device': device,
        'model_name': 'mistralai/Mistral-7B-Instruct-v0.3'
    }
    
    return jsonify(status)

# Create templates directory and basic HTML template
def create_templates():
    """Create templates directory and basic HTML template"""
    templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
    os.makedirs(templates_dir, exist_ok=True)
    
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Mistral-7B Chat</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
        .chat-container { border: 1px solid #ddd; height: 400px; overflow-y: auto; padding: 10px; margin-bottom: 10px; }
        .message { margin-bottom: 10px; padding: 10px; border-radius: 5px; }
        .user-message { background-color: #e3f2fd; text-align: right; }
        .ai-message { background-color: #f5f5f5; }
        .input-container { display: flex; gap: 10px; }
        .input-container input { flex: 1; padding: 10px; }
        .input-container button { padding: 10px 20px; }
        .loading { color: #666; font-style: italic; }
    </style>
</head>
<body>
    <h1>Mistral-7B Chat</h1>
    <div id="chat" class="chat-container"></div>
    <div class="input-container">
        <input type="text" id="messageInput" placeholder="Type your message..." />
        <button onclick="sendMessage()">Send</button>
        <button onclick="clearChat()">Clear</button>
    </div>

    <script>
        function addMessage(message, isUser = false) {
            const chat = document.getElementById('chat');
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${isUser ? 'user-message' : 'ai-message'}`;
            messageDiv.textContent = message;
            chat.appendChild(messageDiv);
            chat.scrollTop = chat.scrollHeight;
        }

        async function sendMessage() {
            const input = document.getElementById('messageInput');
            const message = input.value.trim();
            
            if (!message) return;
            
            addMessage(message, true);
            input.value = '';
            
            // Add loading message
            const loadingDiv = document.createElement('div');
            loadingDiv.className = 'message ai-message loading';
            loadingDiv.textContent = 'Thinking...';
            document.getElementById('chat').appendChild(loadingDiv);
            
            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message })
                });
                
                const data = await response.json();
                
                // Remove loading message
                loadingDiv.remove();
                
                if (data.error) {
                    addMessage('Error: ' + data.error);
                } else {
                    addMessage(data.response);
                }
            } catch (error) {
                loadingDiv.remove();
                addMessage('Error: ' + error.message);
            }
        }

        async function clearChat() {
            try {
                await fetch('/clear', { method: 'POST' });
                document.getElementById('chat').innerHTML = '';
            } catch (error) {
                console.error('Error clearing chat:', error);
            }
        }

        // Allow Enter key to send message
        document.getElementById('messageInput').addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                sendMessage();
            }
        });
    </script>
</body>
</html>"""
    
    with open(os.path.join(templates_dir, 'index.html'), 'w') as f:
        f.write(html_content)

# Initialize model and create templates on startup
if __name__ == '__main__':
    create_templates()
    
    logger.info("Initializing model...")
    if initialize_model():
        logger.info("Model initialized successfully")
    else:
        logger.warning("Model initialization failed")
    
    app.run(debug=True, host='0.0.0.0', port=5001)
