import pandas as pd
import numpy as np
import requests
import json
import os
import sys
from sentence_transformers import SentenceTransformer, util
import torch

# --- CONFIGURATION ---
OPENROUTER_API_KEY = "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" 
MODEL_NAME = "meta-llama/llama-3.3-70b-instruct:free"
CSV_FILE = 'BankFAQs.csv'

class BankingChatbot:
    def __init__(self, csv_path):
        if not os.path.exists(csv_path):
            print(f"Error: {csv_path} not found.")
            sys.exit(1)
            
        print("--- Loading and Indexing Banking Database ---")
        self.df = pd.read_csv(csv_path)
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.question_embeddings = self.embedder.encode(self.df['Question'].tolist(), convert_to_tensor=True)
        print("--- System Ready ---\n")

    def get_matches(self, query, top_k=5):
        query_embedding = self.embedder.encode(query, convert_to_tensor=True)
        cos_scores = util.cos_sim(query_embedding, self.question_embeddings)[0]
        top_results = torch.topk(cos_scores, k=top_k)
        
        matches = []
        seen_answers = set()
        for score, idx in zip(top_results[0], top_results[1]):
            ans = self.df.iloc[idx.item()]['Answer']
            # Avoid sending identical answers to the LLM
            if ans not in seen_answers:
                matches.append({
                    "question": self.df.iloc[idx.item()]['Question'], 
                    "answer": ans, 
                    "score": score.item()
                })
                seen_answers.add(ans)
        return matches

    def get_final_answer(self, query, candidates):
        context = ""
        for i, c in enumerate(candidates):
            context += f"Option {i+1}: {c['answer']}\n"

        # Improved prompt: More permissive of short answers
        prompt = f"""You are a banking FAQ selector.
User Question: {query}

Options from Database:
{context}

Task: 
Pick the option that answers the user's question. 
- If an option is a direct answer (like "7%" or "Yes"), pick it.
- Return ONLY the text of the chosen option.
- If none of the options are relevant, say "I am sorry, I do not have information on that."

Final Answer:"""

        try:
            response = requests.post(
                url="https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json"
                },
                data=json.dumps({
                    "model": MODEL_NAME,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "top_p": 1
                }),
                timeout=10
            )
            return response.json()['choices'][0]['message']['content'].strip()
        except Exception:
            return candidates[0]['answer']

def main():
    bot = BankingChatbot(CSV_FILE)
    print("Bank FAQ Bot is online. Type 'exit' to quit.")
    
    while True:
        user_query = input("\nYou: ").strip()
        if user_query.lower() in ['exit', 'quit']: break
        if not user_query: continue

        matches = bot.get_matches(user_query)
        
        # If the best match is very strong, we trust it.
        # If it's moderate, we let the LLM decide.
        if matches[0]['score'] < 0.30:
            print("Bot: I'm sorry, I don't have information regarding that specific query.")
        else:
            answer = bot.get_final_answer(user_query, matches)
            # Clean up potential "A:" or "Answer:" prefixes the LLM might add
            if answer.startswith("Answer:"): answer = answer.replace("Answer:", "").strip()
            print(f"Bot: {answer}")

if __name__ == "__main__":
    main()