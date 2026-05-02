# Support Triage Agent

This agent triages customer support tickets for HackerRank, Claude, and Visa using a Retrieval-Augmented Generation (RAG) approach with local vector search and the OpenRouter API.

## Architecture & Approach
* **Retrieval:** Uses `ChromaDB` and `sentence-transformers` to index and search the provided local support corpus (`data/`).
* **Reasoning & Routing:** Implements an auto-fallback routing mechanism via OpenRouter to ensure high availability and bypass rate limits. It relies strictly on retrieved context to prevent hallucinations.
* **Safety & Escalation:** Includes explicit filtering for prompt injection, destructive commands, and sensitive account actions (e.g., billing disputes), gracefully escalating them to human agents.

## Setup Instructions

1. Install the required Python dependencies:
   
```bash
   pip install -r requirements.txt

```
2. Create a .env file in the root directory (do not commit this file!) and add your API key:

```bash 
    OPENROUTER_API_KEY=your_openrouter_api_key_here

(Note: The script will also fallback to checking GEMINI_API_KEY if OPENROUTER_API_KEY is not found).
```

3. How to Run

``` bash 
    python main.py
```

4. Expected Output

The script will initialize the local Chroma database, process each ticket from ../support_tickets/support_tickets.csv, and write the final structured predictions (status, product_area, response, justification, request_type) to ../support_tickets/output.csv.
