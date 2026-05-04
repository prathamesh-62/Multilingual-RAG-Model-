from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi
import re

reranker_model = None

def get_reranker_model():
    """
    Initiates a rerank model
    """
    global reranker_model
    
    if reranker_model is None:
        reranker_model = CrossEncoder(
            "BAAI/bge-reranker-base", 
            device="cuda"
            #device="cpu"
        )
    return reranker_model

def rerank_results(query, retrieved_results, top_k=12):
    """
    Reranks FAISS retrieved results using a cross-encoder model.
    """
    
    print("\n------ RERANK DEBUG ------")
    print("Candidates:", len(retrieved_results))
    
    if isinstance(retrieved_results, str):
        return retrieved_results

    pairs = [(query, item["text"]) for item in retrieved_results]
    
    model = get_reranker_model()
    scores = model.predict(pairs)

    for item, score in zip(retrieved_results, scores):
        item["rerank_score"] = float(score)

    reranked = sorted(
        retrieved_results, 
        key=lambda x: x["rerank_score"], 
        reverse=True
    )
    
    print("Done Reranking")
    return reranked[:top_k]

def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())

def bm25_search(query, metadata, k=20):
    
    if not metadata:
        return []

    corpus = [item["text"] for item in metadata]
    tokenized_corpus = [tokenize(doc) for doc in corpus]


    bm25 = BM25Okapi(tokenized_corpus)


    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(
        zip(metadata, scores),
        key=lambda x: x[1],
        reverse=True
    )

    results = [
        {
            "score": float(item[1]),
            "doc_name": item[0]["doc_name"],
            "language": item[0]["language"],
            "source": "bm25",
            "text": item[0]["text"]
            
        } for item in ranked[:k]
    ]
    
    print("Done BM25")
    return results