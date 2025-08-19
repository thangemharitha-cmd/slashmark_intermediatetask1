@@ -0,0 +1,58 @@
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
# Load pre-trained DialoGPT model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")
# Sample preset conversation to demonstrate capability
conversations = [
    "Hi there!",
    "I'm feeling a bit low today.",
    "Can you tell me a joke?",
    "What's the capital of France?",
    "I love pizza.",
    "What's your name?",
    "Bye for now"
]
chat_history_ids = None
step = 0
print("\n🤖 Welcome to your AI Chatbot!")
print("📌 Sample conversations starting...\n")
# Run sample conversation first
for user_input in conversations:
    print(f"You: {user_input}")
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors='pt')
    bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1) if step > 0 else new_input_ids
    chat_history_ids = model.generate(
        bot_input_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        top_k=50,
        top_p=0.95
    )
    bot_response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
    print(f"🤖 Bot: {bot_response}\n")
    step += 1
# Reset for user input
chat_history_ids = None
step = 0
print("🤖 Now it's your turn! Start chatting below. Type 'exit' or 'bye' to quit.\n")
# Real-time interactive chat loop
while True:
    user_input = input("You: ")
    if user_input.lower() in ['exit', 'quit', 'bye']:
        print("🤖 Bot: Goodbye! See you again soon.")
        break
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors='pt')
    bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1) if step > 0 else new_input_ids
    chat_history_ids = model.generate(
        bot_input_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        top_k=50,
        top_p=0.95
    )
    bot_response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
    print(f"🤖 Bot: {bot_response}\n")
    step += 1