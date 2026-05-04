import re
from db_handler import search_faiss, get_document_chunks
from llm_loader_hf import main_llm, main_llm_summary, translation_llm, intent_llm, query_rewrite_llm
from database import save_message, get_chat_documents, get_chat_messages
from chain import build_qa_chain, summarize_document, build_translation_chain

# =====================================================
# Helper
# =====================================================
# def needs_rewrite(query: str) -> bool:
#     """
#     Checks if user query is context-dependent.
#     """
#     q = query.lower()

#     pronouns = [
#         "this", "that", "it", "they", "them", "these", "those",
#         "he", "she", "his", "her", "their", "its",
#         "यह", "वह", "ये", "वे", "इस", "उस", "इन", "उन",
#         "इसका", "उसका", "इनका", "उनका"
#     ]

#     phrases = [
#         "this clause", "that clause", "this section", "that section",
#         "this part", "that part",
#         "above clause", "below clause",
#         "mentioned above", "mentioned earlier",
#         "as stated above", "as mentioned",
#         "the above", "the below",
#         "इस धारा", "उस धारा", "इस भाग", "उस भाग",
#         "ऊपर बताया गया", "नीचे दिया गया"
#     ]

#     followups = [
#         "what about", "and what about",
#         "explain this", "explain that",
#         "tell me more", "why is that",
#         "how does that work",
#         "इसके बारे में क्या", "और बताओ", "और समझाओ"
#     ]

#     if len(q.split()) <= 3:
#         return True

#     if any(p in q for p in pronouns + phrases + followups):
#         return True

#     return False

def needs_rewrite(query: str) -> bool:
    """
    Trigger rewrite ONLY for context-dependent follow-up queries.
    Prevent rewriting of normal standalone questions.
    """

    q = query.lower().strip()

    pronouns = {
        "this", "that", "it", "they", "them", "these", "those",
        "he", "she", "his", "her", "their", "its",
        "this one", "that one"
    }

    pronouns_hi = {
        "यह", "वह", "ये", "वे", "इस", "उस", "इन", "उन",
        "iska", "uska", "iske", "uske"
    }


    followups = [
        "what about", "and what about", "tell me more", "explain this", "explain that", "why is that", "how does that work", "elaborate", "continue"
    ]


    safe_starters = (
        "what is", "who is", "why is", "when is", "where is", "how is", "define", "summarize", "explain"
    )

    if q.startswith(safe_starters):
        tokens = set(re.findall(r"\w+", q))
        if not (tokens & pronouns):
            return False

    short_contextual = {
        "why?", "how?", "what?", "explain", "meaning?", "and?"
    }

    if q in short_contextual:
        return True

    tokens = set(re.findall(r"\w+", q))

    if tokens & pronouns:
        return True

    if any(p in q for p in pronouns_hi):
        return True

    if any(p in q for p in followups):
        return True

    return False


def is_targeted_summary(user_input: str) -> bool:

    text = user_input.lower()

    # -------- STRONG STRUCTURE KEYWORDS --------
    keywords = [
        "section", "clause", "article", "subsection",
        "chapter", "provision", "rule", "paragraph",
        "धारा", "अनुच्छेद", "खंड", "भाग",
        "अध्याय", "उपधारा", "प्रावधान",
        "dhara", "adhyay", "khand",
    ]

    # -------- EXPLICIT PARTIAL PHRASES --------
    partial_phrases = [
        "this section", "that section",
        "this clause", "only this part",
        "only this section", "specific section",

        "इस धारा", "उस धारा", "केवल इस भाग", "इस भाग का",

        "yeh section", "sirf yeh part",
    ]

    # -------- CHECK 1: keyword --------
    keyword_hit = any(word in text for word in keywords)

    # -------- CHECK 2: phrase --------
    phrase_hit = any(p in text for p in partial_phrases)

    # -------- CHECK 3: pattern (VERY POWERFUL) --------
    pattern_hit = bool(re.search(
        r"(section|clause|article|धारा|अनुच्छेद)\s*\d+",
        text
    ))

    return keyword_hit or phrase_hit or pattern_hit
    
def rewrite_query(user_input: str, chat_history: list) -> str:
    """
    Converts a context-dependent query into a standalone query.
    """

    prompt = f"""
You are a STRICT query rewriting system.

Rewrite the user query into a COMPLETE standalone query.

STRICT RULES:
1. Resolve references like "this", "that", "it" using the MOST RECENT assistant message.
2. ONLY replace references with explicit identifiers (e.g., "Clause 5", "Section 10", "धारा 5").
3. DO NOT replace with descriptions (e.g., "termination clause").
4. DO NOT add new information.
5. DO NOT explain, summarize, or infer meaning.
6. DO NOT change the intent of the question.
7. Preserve original wording as much as possible (including verbs).
8. DO NOT change verbs (e.g., "say" must remain "say").
9. If query has no explicit reference word ("this", "that", "it") → return unchanged.
10. If no clear reference exists → return original query.
11. Maintain correct grammar.
12. Use ONLY ONE language (same as user query).
13. Output ONLY ONE sentence (the rewritten query).
14. Remove phrases like "above", "below", and replace with the actual entity.
15. Remove redundant repeated phrases.
16. For long queries, preserve full sentence structure — only replace references.

IMPORTANT:
- If last assistant message mentions a clause/section, assume references point to it.
- Prefer exact identifiers over descriptions.

CHAT HISTORY:
{chat_history}

USER QUERY:
{user_input}

REWRITTEN QUERY:
"""

    try:
        rewritten = query_rewrite_llm.invoke(prompt).strip()
        print("Original query: ", user_input, " Formatted querty: ", rewritten)
        return rewritten if rewritten else user_input
    except:
        print("Query formatting ERROR")
        return user_input 

# =====================================================
# Intent Classifier
# =====================================================
def detect_user_intent(user_input: str) -> str:
    """
    Detect intent:
    - qa
    - summary
    - translate
    """
    
    prompt = f"""
You are a strict task classifier.

Classify the user query into ONE of:
- qa: asking question about document
- summary: asking to summarize document
- translate: asking to translate text

UNDERSTAND INTENT (not just keywords):

1. qa:
   - Asking for specific information, facts, reasons, conditions
   - Asking "what", "why", "how", "क्यों", "कैसे", "क्या"
   - Asking about a part of the document
   - Asking explanation of a specific concept

2. summary:
   - Asking for overall meaning of document
   - Asking to explain entire document
   - Asking for main points / gist / overview
   - Hindi equivalents like:
     "पूरा समझाओ", "संक्षेप में बताओ", "मुख्य बिंदु बताओ"

3. translate:
   - Asking to convert language
   - Asking to change to Hindi or English

IMPORTANT RULES:
- If user asks about a SPECIFIC detail → qa
- If user asks about ENTIRE document → summary
- If unsure → qa
- Language (Hindi/English/mixed) does NOT matter

Return ONLY one word: qa OR summary OR translate

User input:
{user_input}
"""

    try:
        result = intent_llm.invoke(prompt).strip().lower()
        print("intent:" + result)
        if result in ["qa", "summary", "translate"]:
            return result

        return "qa"

    except Exception as e:
        print("INTENT DETECTION ERROR:")
        print(type(e))
        print(str(e))
        return "qa"
        
# =====================================================
# Main
# =====================================================    
def process_user_message(chat_id, user_input, chat_language):

    
    chat_messages = get_chat_messages(chat_id)[-6:]  
    
    if len(chat_messages) >= 1 and needs_rewrite(user_input):
        rewritten_query = rewrite_query(user_input, chat_messages)
        print("REWRITTEN QUERY:", rewritten_query)
    else:
        rewritten_query = user_input

    save_message(chat_id, "user", user_input)
    intent = detect_user_intent(rewritten_query)
        
    # ---------------- TRANSLATE ----------------
    if intent == "translate":
    
        documents = get_chat_documents(chat_id)
    
        if not documents:
            response = "No documents uploaded."
            save_message(chat_id, "assistant", response)
            return response
    
        target_language = "hi" if chat_language == "en" else "en"
    
        translation_chain = build_translation_chain(
            translation_llm,
            target_language
        )
    
        all_translated_chunks = []
    
        BATCH_SIZE = 10
    
        for doc_name, _ in documents:
    
            chunks, _ = get_document_chunks(chat_id, doc_name)
    
            if not chunks:
                continue

            for i in range(0, len(chunks), BATCH_SIZE):
                batch = chunks[i:i + BATCH_SIZE]
    
                combined_text = "\n\n-----\n\n".join(batch)
    
                translated = translation_chain.invoke({
                    "text": combined_text
                })
    
                all_translated_chunks.append(translated)
    
        if not all_translated_chunks:
            response = "Document content not available for translation."
        else:
            response = "\n\n".join(all_translated_chunks)
            
    # ---------------- SUMMARY ----------------
    elif intent == "summary":

        documents = get_chat_documents(chat_id)
    
        if not documents:
            response = "No documents uploaded."
    
        else:
    
            targeted = is_targeted_summary(rewritten_query)
            if targeted:
    
                results = search_faiss(rewritten_query, chat_id, k=20)
    
                if isinstance(results, str) or not results:
                    response = "Relevant section not found in document."
    
                else:
                    selected_chunks = [item["text"] for item in results]
    
                    response = summarize_document(
                        main_llm_summary,
                        selected_chunks,
                        chat_language,
                    )

            else:
    
                all_chunks = []
    
                for doc_name, _ in documents:
                    chunks, _ = get_document_chunks(chat_id, doc_name)
                    all_chunks.extend(chunks)
    
                if not all_chunks:
                    response = "Document index missing. Please upload the document again."
                else:
                    response = summarize_document(
                        main_llm_summary,
                        all_chunks,
                        chat_language,
                    )
    # ---------------- QA ----------------
    else:

        documents = get_chat_documents(chat_id)

        if not documents:
            response = "Please upload a document first."
            save_message(chat_id, "assistant", response)
            return response

        results = search_faiss(rewritten_query, chat_id)
            
        if isinstance(results, str):
            response = results
            save_message(chat_id, "assistant", response)
            return response
    
        if not results:
            response = "Not found in document"
            save_message(chat_id, "assistant", response)
            print("DEBUG: CHAT ENGINE - retrieval returned empty list. From chat_engine inside process_user_message.")
            return response

        chat_context = "\n".join([
            f"{'User' if role=='user' else 'Assistant'}: {content}"
            for role, content in chat_messages[-2:]
        ])
        
        retrieved_context = "\n\n".join([item["text"] for item in results])

        context = f"""
Always prioritize DOCUMENT CONTEXT.
Use CHAT HISTORY only to resolve ambiguity.
Do NOT answer from chat history alone.

---------------------
DOCUMENT CONTEXT:
{retrieved_context}
---------------------

CHAT HISTORY:
{chat_context}
---------------------
"""
        
        qa_chain = build_qa_chain(
            main_llm,
            chat_language,
        )
    
        response = qa_chain.invoke({
            "context": context,
            "question": rewritten_query
        })

    save_message(chat_id, "assistant", response)
    
    if response.strip() == "Not found in document":
        print("DEBUG: LLM decided answer not present in context. From chat_engine inside process_user_message.")
    
    return response