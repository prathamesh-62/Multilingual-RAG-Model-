import os
import re
import json
import faiss
import numpy as np
from reranker import rerank_results, bm25_search
from chunking import embed_query, create_text_chunks, embed_documents

def get_document_paths(chat_id, doc_name):
    """
    Creates and returns file paths for storing
    FAISS index and metadata for a specific document
    inside a chat session.
    """

    base_path = os.path.join("vector_store", f"chat_{chat_id}")
    os.makedirs(base_path, exist_ok=True)

    safe_doc_name = re.sub(r'[^a-zA-Z0-9_-]', '_', doc_name)

    index_path = os.path.join(base_path, f"{safe_doc_name}.index")
    metadata_path = os.path.join(base_path, f"{safe_doc_name}_metadata.json")

    return index_path, metadata_path

def load_or_create_index(chat_id, doc_name, dimension=768):
    """
    Loads or creates a FAISS index for a specific document.
    """

    index_path, metadata_path = get_document_paths(chat_id, doc_name)

    if os.path.exists(index_path):
        index = faiss.read_index(index_path)

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        print(f"Loaded FAISS index for document '{doc_name}'")
    else:
        index = faiss.IndexFlatIP(dimension)
        metadata = []
        print(f"Created new FAISS index for document '{doc_name}'")

    return index, metadata
    
def save_index(index, metadata, chat_id, doc_name):
    """
    Saves the FAISS index and metadata
    for a specific document.
    """

    index_path, metadata_path = get_document_paths(chat_id, doc_name)

    faiss.write_index(index, index_path)

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)

def add_document_to_index(text, doc_name, language, chat_id):
    """
    Creates a separate FAISS index per document.
    """
    
    index, metadata = load_or_create_index(chat_id, doc_name)

    chunks = create_text_chunks(text)
    embeddings = embed_documents(chunks)

    index.add(embeddings)

    new_metadata = [
        {
            "doc_name": doc_name,
            "language": language,
            "text": chunk,
        }
        for chunk in chunks
    ]

    metadata.extend(new_metadata)

    save_index(index, metadata, chat_id, doc_name)

    print(f"{doc_name} indexed successfully.")

def search_faiss(query, chat_id, k=30, doc_name=None):
    """
    Performs semantic search across all documents
    inside a chat session.
    """
    
    base_path = os.path.join("vector_store", f"chat_{chat_id}")

    if not os.path.exists(base_path):
        print("DEBUG: FAISS - vector store missing. From db_handler inside search faiss.")
        return "Not found in document"

    query_vec = embed_query(query)
    query_vec = np.expand_dims(query_vec, axis=0)

    

    if doc_name:
        safe_doc_name = re.sub(r'[^a-zA-Z0-9_-]', '_', doc_name)
        index_files = [f"{safe_doc_name}.index"]
    else:
        # Search all documents
        index_files = [
            f for f in os.listdir(base_path)
            if f.endswith(".index")
        ]

    if not index_files:
        print("DEBUG: FAISS - no index files found. From db_handler inside search faiss.")
        return "Not found in document"
    
    all_metadata = []
    faiss_results = []
    
    for file in index_files:

        index_path = os.path.join(base_path, file)
        
        if not os.path.exists(index_path):
            continue

        metadata_path = os.path.join(
            base_path,
            f"{file.replace('.index','')}_metadata.json"
        )

        index = faiss.read_index(index_path)
        
        if not os.path.exists(metadata_path):
            continue
        
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
                
        all_metadata.extend(metadata)
            
        if index.ntotal == 0:
            print(f"Skipping empty index: {file}")
            continue
            
        effective_k = min(k * 2, index.ntotal)
    
        distances, indices = index.search(query_vec, effective_k)
            
        for idx, score in zip(indices[0], distances[0]):
            if 0 <= idx < len(metadata):
                faiss_results.append({
                    "score": float(score),
                    "doc_name": metadata[idx]["doc_name"],
                    "language": metadata[idx]["language"],
                    "source": "faiss",
                    "text": metadata[idx]["text"]
                })
       

    if not faiss_results:
        print("DEBUG: FAISS - retrieval returned zero results. From db_handler inside search faiss.")
        return "Not found in document"

    faiss_results = sorted(
        faiss_results,
        key=lambda x: x["score"],
        reverse=True
    )
    
    faiss_results = faiss_results[:k]
    bm25_results = bm25_search(query, all_metadata)
    
    combined_results = faiss_results + bm25_results
    
    unique = {}
    for item in combined_results:
        text = item["text"]
        
        if text not in unique or item["score"] > unique[text]["score"]:
            unique[text] = item
    
    all_results = list(unique.values())
    if not all_results:
        return "Not found in document"
        print("DEBUG: Retrieval returned zero FAISS results")
        
    reranked = rerank_results(query, all_results)
        
    return reranked

def get_document_chunks(chat_id, doc_name):
    """
    Retrieves all chunks for a specific document.
    """

    index_path, metadata_path = get_document_paths(chat_id, doc_name)

    if not os.path.exists(metadata_path):
        return [], None

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    chunks = [entry["text"] for entry in metadata]
    language = metadata[0]["language"] if metadata else "en"

    return chunks, language