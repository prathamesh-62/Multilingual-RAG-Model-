from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

embedding_model = None

def get_embedding_model():
    global embedding_model

    if embedding_model is None:

        embedding_model = SentenceTransformer(
            "intfloat/multilingual-e5-base",
            device="cuda"
            #device="cpu"
        )

    return embedding_model

def create_text_chunks(text: str):
    """
    Splits a long document into smaller overlapping text chunks 
    suitable for embedding and semantic search.
    """
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=250,
        separators = [
             "\n\n",
             "\n",
             "CHAPTER", "Chapter",
             "Section", "Article", "Clause",
             "धारा", "अध्याय", "नियम",
             ".",
             "।",
             "?", "!", ":", ";", ")"
        ]
    )
    chunks = text_splitter.split_text(text)
    
    print("Chunks created:", len(chunks))
    print("Average chunk length:", sum(len(c) for c in chunks)/len(chunks))
    
    return chunks

def embed_documents(chunks):
    """
    Converts multilingual text chunks (Hindi or English)
    into dense vector embeddings using E5-base.
    """
    
    formatted_chunks = [f"passage: {chunk}" for chunk in chunks]
    
    model = get_embedding_model()
    embeddings = model.encode(
        formatted_chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings

def embed_query(query: str):
    """
    Converts a user query (Hindi or English) into a normalized
    dense vector embedding for semantic search.
    """
    
    formatted_query = f"query: {query}"
    
    model = get_embedding_model()
    return model.encode(
        formatted_query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )