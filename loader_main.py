import os
import unicodedata
from docx import Document
from pdf_processing import load_pdf

def load_document(file_path: str) -> tuple:
    """
    Loads a document based on its file extension.
    """
    
    doc_name = os.path.basename(file_path)
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        text = load_pdf(file_path)
    elif ext == ".docx":
        text = load_docx(file_path)
    elif ext == ".txt":
        text = load_txt(file_path)
    else:
        raise ValueError("Unsupported file format")

    return doc_name, text

def load_docx(file_path: str) -> str:
    """
    Extracts text from a DOCX file.
    """
    
    doc = Document(file_path)
    text = []
    
    for para in doc.paragraphs:
        if para.text.strip():
            text.append(para.text)
            
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                text.append(row_text)

    full_text = "\n".join(text)
    full_text = unicodedata.normalize("NFKC", full_text)

    return full_text.strip()

def load_txt(file_path: str) -> str:
    """
    Loads text from a TXT file with automatic
    encoding fallback support.
    """
    
    encodings = ["utf-8", "utf-16", "utf-8-sig", "latin-1"]
    
    for enc in encodings:
        try:
            with open(file_path, "r", encoding=enc) as f:
                text = f.read()
                break
        except:
            continue
    else:
        raise ValueError("Could not decode file.")

    text = unicodedata.normalize("NFKC", text)

    return text.strip()