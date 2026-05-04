import re
import unicodedata
from langdetect import detect_langs, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

# ----- Initializing Hindi Normalizer -----
factory = IndicNormalizerFactory()
hindi_normalizer = factory.get_normalizer("hi")

# =====================================================
# Helper Function
# =====================================================

def fix_devanagari_spacing(text: str) -> str:
    """
    Fix common Hindi PDF extraction spacing issues.
    """    
    # Fix broken matras
    text = re.sub(r'([क-ह])\s+([ािीुूेैोौंःँ])', r'\1\2', text)
    
    return text
def remove_noise_patterns(text: str) -> str:
    """
    Conservative noise removal:
    - Removes URLs
    - Removes obvious page markers
    - Removes exact duplicate lines (headers/footers)
    Keeps everything else intact.
    """

    lines = text.split("\n")
    cleaned_lines = []
    seen = set()

    for line in lines:
        line_strip = line.strip()

        if not line_strip:
            continue

        if re.search(r'http\S+|www\.', line_strip):
            continue

        if re.match(r'^\d+\s+[A-Za-z0-9\-+]+$', line_strip):
            continue

        if re.match(r'^[^A-Za-z\u0900-\u097F]+$', line_strip):
            continue
            
        if line_strip in seen:
            continue
        seen.add(line_strip)

        cleaned_lines.append(line_strip)

    return "\n".join(cleaned_lines)

def detect_language(text: str) -> dict:
    """
    Detects whether text is English or Hindi.
    """
    DetectorFactory.seed = 0
    
    if len(text.split()) < 5:
        return {"language": "unknown", "confidence": 0.0, "reason": "text length"}

    try:
        detections = detect_langs(text)
        
        if not detections:
            return {"language": "unknown", "confidence": 0.0}

        top_lang = detections[0]
        lang = top_lang.lang
        confidence = top_lang.prob

        if lang not in ["en", "hi"]:
            return {"language": "unknown", "confidence": confidence}

        return {"language": lang, "confidence": round(confidence, 4)}

    except LangDetectException:
        return {"language": "unknown", "confidence": 0.0}

# =====================================================
# Main
# =====================================================

def clean_text(text, language='en', final=True):
    """
    Cleans and normalizes English and Hindi text.
    
    Modes:
    - final=True → Full cleaning for embedding / storage
    - final=False → Light cleaning for language detection
    """
    text = unicodedata.normalize("NFKC", text)

    if final:
        if language == "hi":
            text = hindi_normalizer.normalize(text)
            text = fix_devanagari_spacing(text)
            
        text = remove_noise_patterns(text)
        text = re.sub(r'\b\d+\s+[A-Za-z]*\d+[A-Za-z0-9\-+]*\b', '', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'(?<![।.!?])\n(?=[a-zA-Z\u0900-\u097F])(?!(\d+\.|\(\w\)))', ' ', text)
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\s*\+\s*', ' ', text)

        print("Done Final Clean")
        return text.strip()

    else:
        # LIGHT CLEAN (keep as-is but slightly improved)
        text = re.sub(r"http\S+", "", text)
        text = re.sub(r"\d+", "", text)
        text = re.sub(r"[^A-Za-z\u0900-\u097F\s।]", "", text)
        text = re.sub(r'\s+', ' ', text)
        
        print("Done Light Clean")
        return text.strip()
