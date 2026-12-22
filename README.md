# PaperBrain AI

**[Try the live demo](https://fatima-paperbrain.streamlit.app)** You need your own free Gemini API key to use it. It may take a minute to wake up.

Upload PDFs and chat with their content, get summaries, quizzes, MCQs, and
plain-language explanations — powered by a Retrieval-Augmented Generation
(RAG) pipeline using Gemini (free tier) + FAISS.

Built for the Axorvian Internship Program — Task 4.

---

## Features
- Multi-PDF upload and processing
- Chat with document content (grounded, cites source page/document)
- Summarize entire document or a specific section/topic
- Generate open-ended quiz questions
- Generate MCQs with 4 options each
- Explain difficult concepts in simple language
- Download generated summary as a file
- Full chat history within the session

## Evaluation-Driven Development
The repo includes scripts to measure the pipeline. No results are published yet.
- `eval/run_evaluation.py` — measures retrieval hit-rate & answer accuracy against a 20-question ground-truth set
- `eval/chunking_experiment.py` — compares chunk size/overlap combinations
- `eval/embedding_comparison.py` — compares Gemini vs. local embeddings
- `eval/embedding_visualization.py` — PCA plot of the embedding space
- `eval/hallucination_check.py` — measures how often answers stay grounded in retrieved context

## Project Structure
```text
paperbrain-ai/
├── pdf_assistant/            # The app
│   ├── app.py                # Streamlit UI
│   ├── config.py             # Settings, read from .env
│   ├── pdf_processor.py      # Text extraction (PyMuPDF)
│   ├── chunking.py           # Text splitting
│   ├── vector_store.py       # FAISS index and search
│   ├── gemini_client.py      # Embeddings and generation
│   ├── prompts.py            # Prompt templates
│   └── rag_chain.py          # Ties the pipeline together
├── eval/                     # Evaluation scripts and 20 test questions
├── tests/                    # Unit tests, no API key needed
└── docs/project_report.pdf
```

## Tech Stack
| Component        | Choice                                   |
|-------------------|-------------------------------------------|
| Interface          | Streamlit                                 |
| LLM (generation)   | Google Gemini API (gemini-3.6-flash)      |
| Embeddings         | Google Gemini API (gemini-embedding-001)  |
| Vector Search      | FAISS (IndexFlatL2)                       |
| Text Extraction    | PyMuPDF (fitz)                            |
| Chunking           | LangChain (RecursiveCharacterTextSplitter) |
| Config Management  | python-dotenv                             |

## Getting Started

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
```env
GEMINI_API_KEY=your_actual_key_here
EMBEDDING_MODEL=models/gemini-embedding-001
CHAT_MODEL=gemini-3.6-flash
CHUNK_SIZE=800
CHUNK_OVERLAP=150
TOP_K=4
TEMPERATURE=0.3
```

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

## Evaluation Harness
This project includes a full evaluation suite to measure the RAG pipeline's
quality quantitatively, rather than relying on manual spot-checks:

```bash
python eval/run_evaluation.py            # retrieval hit-rate + answer accuracy
python eval/chunking_experiment.py        # chunk size/overlap comparison
python eval/embedding_comparison.py       # Gemini vs. local embeddings
python eval/embedding_visualization.py    # PCA plot of chunk embeddings
python eval/hallucination_check.py        # groundedness/faithfulness check
```
Place a test PDF at `data/sample_ds_document.pdf` before running these.

## Running Unit Tests
```bash
pip install -r requirements-dev.txt
pytest tests/
```

## How the RAG Pipeline Works
1. **PDF Upload** → text extracted per page via PyMuPDF (`pdf_processor.py`)
2. **Chunking** → text split into overlapping chunks via LangChain (`chunking.py`)
3. **Embedding** → each chunk converted to a vector via Gemini's embedding model (`gemini_client.py`)
4. **Indexing** → vectors stored in a FAISS index alongside a text lookup (`vector_store.py`)
5. **Retrieval** → user query embedded and matched against the index (`vector_store.py`)
6. **Generation** → retrieved chunks + a feature-specific prompt sent to Gemini (`prompts.py`, `rag_chain.py`)
7. **Display** → response rendered in the relevant Streamlit tab (`app.py`)

## Documentation
See [`docs/project_report.pdf`](docs/project_report.pdf) for the full internship
report — architecture, prompt engineering approach, screenshots, and
challenges faced.

## Possible Future Improvements
- Populate the evaluation harness with real results and add a formal
  "Experiments & Results" section to the report
- Add a keyword/embedding-based pre-filter for stricter topic enforcement
- Extend multi-PDF support with clearer per-source citation in the chat UI
- Add voice input/output as a bonus feature

## License
MIT