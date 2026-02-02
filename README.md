# 📄 RAG-based PDF Question Answering System

This project implements a **Retrieval-Augmented Generation (RAG)** system that enables users to ask natural language questions about the content of PDF documents.

The system retrieves the most relevant document chunks using vector similarity search and generates accurate answers using a **local / open-source Large Language Model (LLM)** — without relying on OpenAI APIs.

---

## 🚀 Features
- 📑 Load and parse PDF documents
- ✂️ Split text into semantic chunks
- 🧠 Generate embeddings using Sentence Transformers
- 📦 Store and search vectors using FAISS
- 🔍 Retrieve relevant context with similarity search
- 🤖 Generate answers using a local HuggingFace LLM (FLAN-T5)
- 💬 Optional integration with a Telegram Bot
- 🔐 Secure token handling using environment variables

---

## 🧠 Technologies Used
- **Python 3.10+**
- **LangChain (LCEL-based RAG pipeline)**
- **FAISS** – Vector database
- **HuggingFace Transformers**
- **Sentence-Transformers**
- **python-telegram-bot** (for Telegram integration)
- **Streamlit** (optional UI)

---

## 📂 Project Structure

RAG-PDF-QA/
│
├── data/
│ └── ai_concepts.pdf # Sample PDF document
│
├── faiss_index/ # Vector store (generated)
│
├── ingest.py # PDF ingestion & vectorization
├── app.py # CLI-based Q&A (optional)
├── telegram_bot.py # Telegram bot integration
├── README.md
└── requirements.txt

---

## 📄 Sample PDF
The included sample PDF contains an **introductory overview of Artificial Intelligence concepts**, including:
- Artificial Intelligence
- Machine Learning
- Deep Learning
- Computer Vision
- Large Language Models (LLMs)
- Retrieval-Augmented Generation (RAG)

This document is used purely for demonstration purposes.

---

## ⚙️ Setup & Installation

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
Ingest the PDF (run once) 
python ingest.py
This step:Loads the PDF, Splits it into chunks, Generates embeddings, Stores them in FAISS
Run the Application
python app.py   #####Option 1: CLI-based Q&A
python telegram_bot.py #####Option 2: Telegram Bot
📌 Author

    HEIAM ZAIOUD
    AI Engineer 
    📧 hheiamzaioud@gmail.com
