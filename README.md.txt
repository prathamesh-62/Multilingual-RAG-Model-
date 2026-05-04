Legal Document Simplifier (RAG-based AI)

Overview
This project is a Retrieval-Augmented Generation (RAG) system designed to:

Answer questions from legal documents
Summarize complex legal text
Translate between English and Hindi
Key Features
Hybrid Retrieval (FAISS + BM25 + Reranker)
Multilingual Support (English + Hindi)
PDF + DOCX + TXT support
Advanced text cleaning + normalization
LLM-based QA, Summarization, Translation
Chat-based interface with memory


Architecture
PDF → OCR → Cleaning → Chunking → Embedding
→ FAISS + BM25 → Reranking → LLM → Answer

Tech Stack
Sentence Transformers (E5 embeddings)
FAISS (vector search)
BM25 (keyword search)
Cross-Encoder reranker
HuggingFace Inference API (LLaMA 3)
Streamlit UI

How to Run
git clone https://github.com/YOUR_USERNAME/Multilingual-RAG-Model.git
cd Multilingual-RAG-Model
pip install -r requirements.txt

export HF_TOKEN=your_token_here   # Linux/Mac
set HF_TOKEN=your_token_here      # Windows

streamlit run app.py


Example Use Cases
Legal document understanding
Government policy analysis
Multilingual legal assistance

Future Improvements
Deploy on cloud
Add citation highlighting
Improve UI/UX

Author
Prathamesh Basatwar
