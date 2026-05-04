import io
import cv2
import fitz
import string
import unicodedata
import pytesseract
import numpy as np
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def load_pdf(file_path: str) -> str:
    """
    Loads a PDF document and extracts text page by page.
    - Attempts digital text extraction first
    - Automatically falls back to OCR when needed
    - Normalizes final combined text
    """
    
    final_pages = []

    with fitz.open(file_path) as doc:
        for page in doc:
            
            digital_text = extract_pdf_text_digital(page)

            if should_use_ocr(page, digital_text):
                print(f"OCR used on page {page.number}")
                page_text = extract_pdf_text_ocr(page)
            else:
                page_text = digital_text

            final_pages.append(page_text)

    final_text = "\n".join(final_pages)
    final_text = unicodedata.normalize("NFKC", final_text)

    return final_text.strip()

def extract_pdf_text_digital(page):
    """
    Extract text using word-level reconstruction.
    This preserves proper word spacing.
    """

    words = page.get_text("words")  

    words = sorted(words, key=lambda w: (round(w[1], 1), w[0]))

    lines = []
    current_line = []
    current_y = None

    for w in words:
        x0, y0, x1, y1, word, *_ = w

        if current_y is None:
            current_y = y0

        if abs(y0 - current_y) < 3:
            current_line.append(word)
        else:
            lines.append(" ".join(current_line))
            current_line = [word]
            current_y = y0

    if current_line:
        lines.append(" ".join(current_line))

    return "\n".join(lines)

def extract_pdf_text_ocr(page):
    """
    Performs OCR on a scanned PDF page
    using Tesseract (Hindi + English support).
    """
    
    pix = page.get_pixmap(dpi=400)
    img = Image.open(io.BytesIO(pix.tobytes()))

    # Convert to OpenCV format
    img = np.array(img)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply thresholding to improve digit clarity
    _, img = cv2.threshold(img, 150, 255, cv2.THRESH_BINARY)

    config = r"--oem 3 --psm 6"

    text = pytesseract.image_to_string(
        img,
        lang="hin+eng",
        config=config
    )

    return text


def should_use_ocr(page, digital_text: str) -> bool:
    """
    Determines whether OCR should be applied
    based on text quality and page content.
    """

    text = digital_text.strip()
    
    if len(text) < 30:
        return True

    printable = sum(c in string.printable for c in text)
    if printable / max(len(text), 1) < 0.85:
        return True

    if text.count("�") > 3:
        return True

    if len(page.get_images()) > 0 and len(text) < 200:
        return True

    return False