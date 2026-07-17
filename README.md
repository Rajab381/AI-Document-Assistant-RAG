# 📄 AI Document Assistant (RAG)

A Retrieval-Augmented Generation (RAG) application built using Python, Sentence Transformers, Hugging Face, and Ollama.

The system reads PDF documents, converts them into semantic embeddings, retrieves the most relevant context, and uses a local LLM to answer user questions.

---

## 🚀 Features

- PDF Text Extraction
- Text Chunking
- Sentence Embeddings
- Semantic Search
- Local LLM (Ollama)
- Retrieval-Augmented Generation (RAG)

---

## 🛠 Tech Stack

- Python
- Ollama
- Llama 3.2
- Sentence Transformers
- Hugging Face
- PyPDF2
- NumPy
- Scikit-Learn

---

## 🧠 How it Works

1. Load PDF
2. Extract Text
3. Split into Chunks
4. Generate Embeddings
5. Retrieve Best Matching Chunk
6. Send Context to Llama 3
7. Generate Final Answer

---

## ▶️ Run

```bash
pip install -r requirements.txt

python app.py