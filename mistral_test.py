import os 
from langchain_mistralai import ChatMistralAI

# Get API key from environment variable or use placeholder
api_key = os.getenv("MISTRAL_API_KEY", "oUL7wctie8zg8HKNoIRv5sa1tYqzvm9L")

if not api_key or api_key == "your_api_key_here":
    print("Please set your MISTRAL_API_KEY environment variable or update the script with a valid Mistral AI API key.")
    print("Get your API key from: https://console.mistral.ai/")
    exit(1)

llm = ChatMistralAI(model="mistral-small", mistral_api_key=api_key)

print("🤖 Mistral AI Chat - Type 'quit' or 'exit' to stop")
print("=" * 50)

# Demo questions for non-interactive mode
demo_questions = [
    "What is artificial intelligence?",
    "Explain machine learning in simple terms",
    "What are the benefits of using AI?",
    "How does deep learning work?"
]

try:
    while True:
        # Get user input
        user_question = input("\n💬 Your question: ").strip()
        
        # Check for exit commands
        if user_question.lower() in ['quit', 'exit', 'bye', 'goodbye']:
            print("👋 Goodbye! Thanks for chatting with Mistral AI!")
            break
        
        # Skip empty inputs
        if not user_question:
            print("❓ Please enter a question.")
            continue
        
        try:
            # Get response from Mistral AI
            print("🤔 Thinking...")
            response = llm.predict(user_question)
            print(f"\n🤖 Mistral AI: {response}")
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            print("Please try again with a different question.")

except EOFError:
    # Handle non-interactive mode (like when running in background)
    print("\n🔄 Running in demo mode...")
    for i, question in enumerate(demo_questions, 1):
        print(f"\n💬 Demo Question {i}: {question}")
        try:
            print("🤔 Thinking...")
            response = llm.predict(question)
            print(f"🤖 Mistral AI: {response}")
        except Exception as e:
            print(f"❌ Error: {str(e)}")
    
    print("\n✨ Demo completed! Run the script interactively to ask your own questions.")
