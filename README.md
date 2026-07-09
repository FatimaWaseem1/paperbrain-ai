# 📄 AI PDF Chat Assistant (RAG)

Upload PDFs and chat with their content, get summaries, quizzes, MCQs, and
plain-language explanations — powered by a Retrieval-Augmented Generation
(RAG) pipeline using Gemini (free tier) + FAISS.

Built for the Axorvian Internship Program — Task 4.

---

## ✨ Features
- Multi-PDF upload and processing
- Chat with document content (grounded, cites source page/document)
- Summarize entire document or a specific section/topic
- Generate open-ended quiz questions
- Generate MCQs with 4 options each
- Explain difficult concepts in simple language
- Download generated summary as a file
- Full chat history within the session

## 🧪 Evaluation-Driven Development
Unlike a typical demo project, this includes a full evaluation harness:
- `eval/run_evaluation.py` — measures retrieval hit-rate & answer accuracy against a 20-question ground-truth set
- `eval/chunking_experiment.py` — compares chunk size/overlap combinations
- `eval/embedding_comparison.py` — compares Gemini vs. local embeddings
- `eval/embedding_visualization.py` — PCA plot of the embedding space
- `eval/hallucination_check.py` — measures how often answers stay grounded in retrieved context

## 🗂️ Project Structure
PythonProject2/
├── Data/
│   └── sample_ds_document.pdf
├── doc/
│   └── PROJECT_REPORT.md
├── pdf_assistant/
│   ├── init.py
│   ├── app.py              # Streamlit UI (upload, chat, tabs for each feature)
│   ├── config.py           # Settings (.env driven)
│   ├── pdf_processor.py    # PyMuPDF text extraction
│   ├── chunking.py         # LangChain recursive text splitting
│   ├── vector_store.py     # FAISS index + similarity search
│   ├── gemini_client.py    # Embeddings + generation wrapper
│   ├── prompts.py          # All prompt templates
│   └── rag_chain.py        # Full pipeline orchestration
├── eval/
│   ├── init.py
│   ├── test_questions.json
│   ├── run_evaluation.py
│   ├── chunking_experiment.py
│   ├── embedding_comparison.py
│   ├── embedding_visualization.py
│   └── hallucination_check.py
├── tests/
│   ├── test_basic.py
│   └── test_chunking.py
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
└── requirements-dev.txt

## 🛠️ Tech Stack
| Component        | Choice                                   |
|-------------------|-------------------------------------------|
| Interface          | Streamlit                                 |
| LLM (generation)   | Google Gemini API (gemini-2.0-flash)      |
| Embeddings         | Google Gemini API (gemini-embedding-001)  |
| Vector Search      | FAISS (IndexFlatL2)                       |
| Text Extraction    | PyMuPDF (fitz)                            |
| Chunking           | LangChain (RecursiveCharacterTextSplitter) |
| Config Management  | python-dotenv                             |

## 🚀 Getting Started

### 1. Get a free Gemini API key
https://aistudio.google.com/app/apikey

### 2. Set up your environment
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

### 3. Configure your API key
Copy `.env.example` to `.env` and fill in your key:
GEMINI_API_KEY=your_actual_key_here
EMBEDDING_MODEL=models/gemini-embedding-001
CHAT_MODEL=gemini-2.0-flash
CHUNK_SIZE=800
CHUNK_OVERLAP=150
TOP_K=4
TEMPERATURE=0.3

### 4. Run the app
From the project root:
```bash
streamlit run pdf_assistant/app.py
```

### 5. Using the app
1. Confirm your Gemini API key is filled in the sidebar
2. Upload one or more PDFs
3. Click **"🔄 Process Document(s)"**
4. Use the tabs — **Chat, Summary, Quiz, MCQs, Explain** — to interact with the document

## 🧪 Evaluation Harness
This project includes a full evaluation suite to measure the RAG pipeline's
quality quantitatively, rather than relying on manual spot-checks:

```bash
python eval/run_evaluation.py            # retrieval hit-rate + answer accuracy
python eval/chunking_experiment.py        # chunk size/overlap comparison
python eval/embedding_comparison.py       # Gemini vs. local embeddings
python eval/embedding_visualization.py    # PCA plot of chunk embeddings
python eval/hallucination_check.py        # groundedness/faithfulness check
```
Place a test PDF at `Data/sample_ds_document.pdf` before running these.

## ✅ Running Unit Tests
```bash
pip install -r requirements-dev.txt
pytest tests/
```

## 🧠 How the RAG Pipeline Works
1. **PDF Upload** → text extracted per page via PyMuPDF (`pdf_processor.py`)
2. **Chunking** → text split into overlapping chunks via LangChain (`chunking.py`)
3. **Embedding** → each chunk converted to a vector via Gemini's embedding model (`gemini_client.py`)
4. **Indexing** → vectors stored in a FAISS index alongside a text lookup (`vector_store.py`)
5. **Retrieval** → user query embedded and matched against the index (`vector_store.py`)
6. **Generation** → retrieved chunks + a feature-specific prompt sent to Gemini (`prompts.py`, `rag_chain.py`)
7. **Display** → response rendered in the relevant Streamlit tab (`app.py`)

## 📄 Documentation
See [`doc/PROJECT_REPORT.md`](doc/PROJECT_REPORT.md) for the full internship
report — architecture, prompt engineering approach, screenshots, and
challenges faced.

## 🔭 Possible Future Improvements
- Populate the evaluation harness with real results and add a formal
  "Experiments & Results" section to the report
- Add a keyword/embedding-based pre-filter for stricter topic enforcement
- Extend multi-PDF support with clearer per-source citation in the chat UI
- Add voice input/output as a bonus feature

## 📜 License
MIT