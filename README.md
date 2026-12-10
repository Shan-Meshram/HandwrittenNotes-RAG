# HandwrittenNotes-KnowledgeBase
# Handwritten Notes Knowledge Base

A personal AI assistant that reads pictures of your handwritten notes, organizes them by meaning, and lets you ask questions about them—giving accurate answers with exact source citations.

## How It Works

1. **Read & Transcribe (`main.py`)**: Scans images of handwritten pages using Groq's vision model (`qwen/qwen3.8-27b`) and turns them into clean Markdown files. It keeps bullet points intact, formats math equations in LaTeX, and flags messy handwriting as `[maybe: "word"]` instead of guessing.
2. **Organize by Meaning (`embed.py`)**: Converts your digitized notes into mathematical representations (embeddings via `BAAI/bge-small-en-v1.5`) and saves them in a local **ChromaDB** database so you can search by concept rather than just exact keywords.
3. **Ask & Cite (`query.py` & `app.py`)**: Provides a clean **Streamlit** web interface where you can ask questions. The system finds the top matching note pages and uses an AI model to answer strictly from your notes, listing the source files used.
4. **Save Conversations (`saveconv.py`)**: Summarizes useful chat sessions using `llama-3.3-70b-versatile` and saves them back into your notes folder as searchable knowledge.
5. **Accuracy Evaluation (`eval/`)**: Includes an automated testing suite (`run_eval.py`) using a golden test set (`golden.json`) and an LLM judge (`openai/gpt-oss-120b`) to measure retrieval accuracy, faithfulness, and refusal handling.

## Project Structure

```text
├── images/          # Raw photos of handwritten notes (.jpg, .jpeg)
├── notes/           # Transcribed Markdown notes + _manifest.json
├── chroma_db/       # Local vector database storing note embeddings
├── eval/            # Automated RAG evaluation scripts, test questions, and results
├── main.py          # Step 1: Converts handwritten images to Markdown
├── embed.py         # Step 2: Indexes Markdown notes into ChromaDB
├── query.py         # Step 3: Searches notes and generates cited answers
├── app.py           # Streamlit chat UI
├── saveconv.py      # Summarizes and saves chat sessions as new notes
└── requirements.txt # Python dependencies
```

## Setup & Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up your API key:**
   Create a `.env` file in the root folder and add your Groq API key:
   ```env
   GroqAPI=your_groq_api_key_here
   ```

## Usage

1. **Add Note Images:** Place photos of your handwritten notes inside the `images/` folder.
2. **Transcribe Notes:** Run the ingestion script to convert images into Markdown:
   ```bash
   python main.py
   ```
3. **Build Search Index:** Embed the Markdown notes into ChromaDB:
   ```bash
   python embed.py
   ```
4. **Start the Assistant:** Launch the web interface to chat with your notes:
   ```bash
   streamlit run app.py
   ```

## Evaluation Results

Tested on an 18-question golden dataset (14 answerable, 4 unanswerable) with `k=3`:
* **Retrieval Hit@3:** 100% (1.000) | **MRR:** 0.905
* **Faithfulness:** 100% (1.000)
* **End-to-End Correctness:** 92.9% (13/14)
* **Refusal Accuracy:** 100% (4/4)