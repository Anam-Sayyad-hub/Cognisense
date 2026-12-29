🧠 Cognisense – AI-Powered PDF Research Assistant

Cognisense is an AI-powered PDF question-answering application built using Retrieval-Augmented Generation (RAG). It allows users to ask questions about PDF documents and receive context-aware answers with relevant source references.

🚀 Features

- PDF text extraction
- Intelligent text chunking
- Semantic search using FAISS
- Keyword-based retrieval using BM25
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- AI-generated answers using Google Gemini
- Source references with page numbers
- Interactive web interface using Streamlit

🛠️ Technologies Used

- Python
- Streamlit
- LangChain Text Splitters
- Sentence Transformers
- FAISS
- BM25
- Google Gemini API
- NumPy
- PyPDF

⚙️ How It Works

1. Upload or provide a PDF document.
2. Extract text from the PDF.
3. Split the extracted text into smaller chunks.
4. Generate embeddings using Sentence Transformers.
5. Store and retrieve relevant information using FAISS.
6. Retrieve keyword matches using BM25.
7. Combine retrieval results using Reciprocal Rank Fusion.
8. Pass the relevant context to Google Gemini.
9. Generate answers with source references.

💡 Project Objective

The objective of Cognisense is to make information retrieval from PDF documents faster and easier through AI-powered question answering.

▶️ How to Run

1. Clone this repository.
2. Install the required dependencies.
3. Configure your Google Gemini API key in a ".env" file.
4. Run the application:

streamlit run main.py

🔐 Environment Variables

Create a ".env" file and add your Gemini API key:

GEMINI_API_KEY=your_api_key_here

Never upload your API key or ".env" file to GitHub.

👩‍💻 Developer

Anam Sayyad

AI/ML Project | 2026

## 📸 Application Preview

![Cognisense Demo](cognisense-demo.png)
