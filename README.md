# RAGSpace – AI-Powered PDF Question Answering System

RAGSpace is a Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions based on their content.

The project is currently under development. I will continue expanding it as I learn new concepts in Generative AI, LangChain, and AI engineering.

## Current Features

- Upload PDF documents.
- Extract text from PDFs using LangChain.
- Split documents into smaller chunks.
- Generate embeddings using Hugging Face.
- Store document embeddings in ChromaDB.
- Retrieve relevant content using similarity search.
- Generate context-aware answers using Groq LLM.
- Chat with uploaded documents through a Flask-based web interface.

## Tech Stack

- **Language:** Python
- **Backend:** Flask
- **LLM Framework:** LangChain
- **Embedding Model:** Hugging Face – `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Database:** ChromaDB
- **LLM:** Groq – `openai/gpt-oss-120b`
- **Frontend:** HTML, CSS

## How It Works

1. Upload a PDF document.
2. Extract and split its text into chunks.
3. Convert chunks into vector embeddings.
4. Store embeddings in ChromaDB.
5. Retrieve relevant chunks based on the user's question.
6. Pass the retrieved context to the LLM to generate an answer.

## Project Structure

```text
MainProject/
│
├── app.py
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── uploads/
├── chroma_RAG_db/
├── .gitignore
└── README.md
```

## Future Enhancements

This is an ongoing learning project. More features and Generative AI concepts will be added as I continue learning.

## Learning Goals

- Understand Retrieval-Augmented Generation (RAG).
- Explore LangChain components and workflows.
- Learn embeddings and vector databases.
- Experiment with different LLMs.
- Build practical Generative AI applications.

---
**Status:** Work in Progress 🚀