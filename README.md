# Flipkart Product Recommender

A product recommendation chatbot built on top of Flipkart product review data. You type a query like "suggest a good phone under 20000" and it returns relevant product recommendations by searching through actual customer reviews using RAG (Retrieval-Augmented Generation).

## How it works

- Product review data is loaded from a CSV and stored as vector embeddings in AstraDB
- When a user asks a question, the app retrieves the most relevant reviews from the vector store
- Those reviews are passed to a Groq LLM (Llama 3) which generates a helpful recommendation response
- The whole thing is served as a Flask web app with a simple chat interface

## Stack

- Flask — web server
- LangChain — RAG pipeline
- AstraDB — vector store
- Groq (Llama 3.1) — language model
- HuggingFace (BAAI/bge-base-en-v1.5) — embeddings
- Prometheus + Grafana — monitoring

## Setup

1. Clone the repo
2. Create a virtual environment and install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in your API keys:
   ```
   cp .env.example .env
   ```
4. Run the app:
   ```
   python app.py
   ```

## Environment variables

See `.env.example` for all required keys. You need accounts on:
- [Groq](https://console.groq.com) for the LLM
- [HuggingFace](https://huggingface.co) for embeddings
- [DataStax AstraDB](https://astra.datastax.com) for the vector database
