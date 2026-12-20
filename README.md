# Smart College Chatbot — Conditional RAG with LangGraph

An agentic college help-desk chatbot that answers student questions from official college documents (prospectus and fee structure). A LangGraph workflow first **classifies** each question and then **routes** it: academic questions are answered from the prospectus, fee questions from the fee-structure PDF, and casual questions directly by the LLM, with no retrieval at all.

## Why conditional RAG?

Plain RAG retrieves context for every question, even "hi" or "thanks". Here the graph decides *whether* and *where* to retrieve, which keeps answers grounded in the right document and avoids wasted retrieval calls.

## How it works

```
            ┌──────────────┐
 START ───> │  classifier  │  LLM labels the query: academic | fee | general
            └──────┬───────┘
     ┌─────────────┼──────────────┐
     ▼             ▼              ▼
academic_rag    fee_rag        general
(prospectus)  (fee PDF)    (no retrieval)
     └─────────────┼──────────────┘
                   ▼
            ┌──────────────┐
            │   response   │  LLM answers, personalised to the student's programme
            └──────┬───────┘
                   ▼
                  END
```

- **State:** student programme, chat messages (with the `add_messages` reducer), query type and retrieved context
- **Retrieval:** PDFs are split into 800-character chunks, embedded with `sentence-transformers/all-MiniLM-L6-v2` and stored in FAISS; the top 3 chunks are retrieved
- **Personalisation:** the student picks a programme (BCA, BBA, B.Com (H)) and answers highlight figures for that programme

## Tech stack

Python · LangGraph · LangChain · Groq · FAISS · Hugging Face Sentence Transformers · PyPDF

## Run it locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your Groq API key.
3. Put your college documents next to the script as `prospectus.pdf` and `fee_structure.pdf` (the original PDFs are not included in this repo).
4. Run:
   ```bash
   python conditional_RAG.py
   ```
5. Choose your programme, ask questions, and type `exit` to quit.

### Example questions

- "What is the minimum attendance required to sit in exams?" → academic route
- "What is the late fee charge for BCA?" → fee route
- "Hi, how are you?" → general route

## Author

**Shivam Kumar** — B.Tech Chemical Engineering, NIT Agartala
