# DocDesk – RAG Document Chatbot

## Project Overview
DocDesk is a document-based chatbot built using Python, Streamlit and Google's Gemini API. It allows users to upload documents and ask questions based on their content.

## Features
- Upload PDF, DOCX, TXT and Markdown documents.
- Extract and process document text.
- Split text into smaller passages.
- Generate embeddings for semantic retrieval.
- Retrieve relevant passages using meaning and keyword search.
- Generate answers using Gemini.
- Display source citations.
- Maintain conversation history.
- Support follow-up questions.

## Technologies Used
- Python
- Streamlit
- Google Gemini API
- NumPy
- PyPDF
- Python-docx
- Retrieval-Augmented Generation (RAG)

## Installation

1. Clone this repository.
2. Create a virtual environment:
   `python -m venv venv`
3. Activate it:
   `venv\Scripts\activate`
4. Install dependencies:
   `pip install -r requirements.txt`
5. Start the application:
   `streamlit run app.py`

Enter your Gemini API key in the application sidebar when prompted.

## Security
Never upload API keys or `.env` files to GitHub.

## Project Purpose
Built as part of a Generative AI internship to learn document processing, embeddings, retrieval and RAG-based chatbot development.