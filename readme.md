🏦 Banking FAQ Chatbot
A precise, retrieval-augmented generation (RAG) chatbot designed to answer banking queries using only predefined FAQ data. This system ensures high accuracy and prevents AI "hallucinations" by forcing the model to select from existing answers rather than generating new ones.

🚀 How It Works
The chatbot uses a two-stage process to provide answers:

1. Semantic Retrieval (The "Search")
When a user asks a question, the system uses a Sentence-Transformer model (all-MiniLM-L6-v2) to convert the query into a mathematical vector. It then compares this vector against the entire BankFAQs.csv database using Cosine Similarity to find the top 5 most relevant matches.

2. LLM Selection (The "Decision")
The top matches are sent to an LLM (e.g., Llama 3.3 70B) via the OpenRouter API. Instead of asking the AI to "write an answer," the system provides a strict prompt:

Input: User's question + Top 5 database matches.

Instruction: "Pick the exact text from the database that best matches the user's intent."

Safety: If none of the options are relevant (i.e., the similarity score is too low or the model judges them as 'Out of Boundary'), it returns a standard fallback message.

🛡️ Boundary Control
This model is configured for Strict Grounding:

Option 1 Check: If the top retrieved match falls below a specific similarity threshold (0.30), the system automatically flags it as "Out of Boundary."

Zero-Gen Policy: The LLM is instructed via system prompts to never add its own opinions, greetings, or explanations. It acts purely as a "Selector."

💡 Note: If the response seems "Out of Boundary" or incorrect, you can refine your query! The model is designed to try again with better context to ensure you get the most accurate official bank response.