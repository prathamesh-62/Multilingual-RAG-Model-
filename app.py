import os
import re
import uuid
import shutil
import hashlib
import tempfile
import streamlit as st

# --------- IMPORT LOCAL COMPONENTS ----------
from loader_main import load_document
from llm_loader_hf import title_llm
from reranker import get_reranker_model
from chunking import get_embedding_model
from db_handler import add_document_to_index
from chat_engine import process_user_message
from cleaner import detect_language, clean_text
from database import rename_chat, delete_chat, get_chat_documents, get_chat_output_language, set_chat_output_language
from database import init_db, authenticate_user, create_user, create_chat, get_user_chats, get_chat_messages, create_document

# =====================================================
# Database Initialization
# =====================================================
init_db()

# =====================================================
# Warmup Function
# =====================================================
@st.cache_resource
def warmup_models():
    get_embedding_model()
    get_reranker_model()
    
st.set_page_config(
    page_title="Legal Text Simplifier",
    layout="wide",
    initial_sidebar_state="expanded"
)
# -------------------------
# PAGE CONFIG
# -------------------------
def load_css():
    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
load_css()   
warmup_models()

# -------------------------
# SESSION STATE INIT
# -------------------------
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "username" not in st.session_state:
    st.session_state.username = None

if "current_chat" not in st.session_state:
    st.session_state.current_chat = None
    
if "chat_language" not in st.session_state:
    st.session_state.chat_language = {}

if "menu_chat_id" not in st.session_state:
    st.session_state.menu_chat_id = None

if "confirm_delete" not in st.session_state:
    st.session_state.confirm_delete = False

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "sidebar_expanded" not in st.session_state:
    st.session_state.sidebar_expanded = True
    
# =====================================================
# LOGIN PAGE
# =====================================================
def login_page():
    st.markdown("""
        <div style="text-align:center; margin-top:100px;">
            <h2>Legal Text Simplifier Login</h2>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    username = st.text_input("Username", key="login_username")
    password = st.text_input("Password", type="password", key="login_password")

    col1, col2 = st.columns(2)

    # ---------------- LOGIN ----------------
    if col1.button("Login", key="login_button"):
        if username and password:

            user_id = authenticate_user(username, password)

            if user_id:
                st.session_state.authenticated = True
                st.session_state.user_id = user_id
                st.session_state.username = username
                st.rerun()
            else:
                st.error("Invalid username or password.")
        else:
            st.error("Enter credentials")

    # ---------------- CREATE ACCOUNT ----------------
    if col2.button("Create Account", key="create_account_button"):
        if username and password:

            created = create_user(username, password)

            if created:
                st.success("Account created successfully. You can now login.")
            else:
                st.error("Username already exists.")
        else:
            st.error("Enter credentials")

# =====================================================
# HELPER FUNCTIONS
# =====================================================
def generate_smart_chat_title(document_text: str, language: str) -> str:
    """
    Generates a short intelligent chat title using the LLM.
    Only first few lines are used.
    """

    sample_text = document_text[:2000]

    if language == "hi":
        prompt = f"""
आप एक सख्त शीर्षक जनरेटर हैं।

कार्य:
दस्तावेज़ के लिए एक छोटा शीर्षक बनाइए।

नियम (सभी का पालन करना अनिवार्य है):
1. शीर्षक में 3 से 5 शब्द होने चाहिए।
2. कोई विराम चिह्न नहीं।
3. कोई व्याख्या नहीं।
4. केवल शीर्षक लौटाएँ।

दस्तावेज़ अंश:
{sample_text}
"""
    else:
        prompt = f"""
You are a strict title generator.

TASK:
Generate a short title for the document.

RULES (must follow ALL):
1. Title must contain between 3 and 5 words.
2. No punctuation.
3. No explanation.
4. Output ONLY the title.
5. Do not repeat the document text.

Document excerpt:
{sample_text}

Title:

"""

    try:
        title = title_llm.invoke(prompt).strip()

        title = re.sub(r"[^\u0900-\u097Fa-zA-Z0-9\s-]", "", title)
        title = re.sub(r"\s+", " ", title).strip()

        if len(title) < 3:
            return "Legal Document"
        
        print(title)
        return title

    except Exception as e:
        print("TITLE GENERATION ERROR:")
        print(type(e))
        print(str(e))
        return "Untitled Document"
    
def process_document(uploaded_file, chat_id):
    file_bytes = uploaded_file.read()


    file_hash = hashlib.sha256(file_bytes).hexdigest()
    uploaded_file.seek(0)

    from database import document_hash_exists

    if document_hash_exists(chat_id, file_hash):
        return {
            "status": "duplicate",
            "message": "This document was already uploaded in this chat."
        }
    
    suffix = os.path.splitext(uploaded_file.name)[1]

    # Createing temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    try:
        # ---------------- LOAD DOCUMENT ----------------
        _, raw_text = load_document(tmp_path)

        if not raw_text or len(raw_text.strip()) < 20:
            return {
                "status": "error",
                "message": "Document appears empty or unreadable."
            }

        # ---------------- DETECT LANGUAGE ----------------
        light_clean = clean_text(raw_text, final=False)
        lang_info = detect_language(light_clean)
        language = lang_info["language"]

        if language == "unknown":
            language = "en"

        # ---------------- FINAL CLEAN ----------------
        final_text = clean_text(raw_text, language=language, final=True)

        # ---------------- GENERATE SMART TITLE ----------------
        doc_name = generate_smart_chat_title(final_text, language)

        # ---------------- HANDLE DUPLICATE DOC NAMES ----------------
        existing_docs = get_chat_documents(chat_id)
        existing_names = [doc[0] for doc in existing_docs]

        original_name = doc_name
        counter = 1

        while doc_name in existing_names:
            doc_name = f"{original_name} ({counter})"
            counter += 1

        # ---------------- SAVE DOCUMENT IN DB ----------------
        create_document(chat_id, doc_name, language, file_hash)

        # ---------------- RENAME CHAT IF FIRST DOC ----------------
        if not existing_docs:
            rename_chat(chat_id, doc_name)

        # ---------------- ADD TO FAISS INDEX ----------------
        add_document_to_index(
            text=final_text,
            doc_name=doc_name,
            language=language,
            chat_id=chat_id
        )

        return {
            "status": "success",
            "renamed": not existing_docs
        }

    except Exception as e:
        return {
            "status": "error",
            "message": f"Error processing document: {str(e)}"
        }

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# =====================================================
# MAIN CHAT UI
# =====================================================

def chat_ui():
    # ---------------- TOP NAV BAR ----------------
    col1, col2, col3 = st.columns([6, 2, 2], vertical_alignment="center")
    
    with col1:
        st.markdown("""
            <h2 style='margin:0; font-weight:600;'>
            Legal Text Simplification and QA
            </h2>
            """, unsafe_allow_html=True)
    
    with col2:
        st.button(f"👤 {st.session_state.username}", disabled=True, use_container_width=True, key="username_display")
    
    with col3:
        if st.button("Logout", use_container_width=True, key="logout_button"):
            st.session_state.authenticated = False
            st.session_state.username = None
            st.session_state.user_id = None
            st.session_state.current_chat = None
            st.session_state.menu_chat_id = None
            st.session_state.confirm_delete = False
            st.rerun()
    
    st.divider()
    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.markdown("""
        <h3 style='margin-bottom:5px;'>Chats</h3>
        """, unsafe_allow_html=True)

        if st.button("New Chat", use_container_width=True, key="new_chat_button"):
            chat_id = str(uuid.uuid4())
            create_chat(chat_id, st.session_state.user_id)
            st.session_state.current_chat = chat_id
            st.rerun()

        st.divider()

        user_id = st.session_state.user_id
        chats = get_user_chats(user_id)
        
        for chat_id, title in chats:
        
            is_active = chat_id == st.session_state.current_chat
            col1, col2 = st.columns([8, 2])
        
            button_label = f"● {title}" if is_active else title

            if is_active:
                button_key = f"active_chat_{chat_id}"
            else:
                button_key = f"inactive_chat_{chat_id}"
            
            if col1.button(button_label, key=button_key, use_container_width=True):
                st.session_state.current_chat = chat_id
                st.rerun()
        
            if col2.button("⋮", key=f"menu_{chat_id}"):
                st.session_state.menu_chat_id = chat_id
                st.rerun()
        
        # ---------------- CHAT MENU ----------------
        if st.session_state.menu_chat_id:

            selected_id = st.session_state.menu_chat_id
            st.divider()
            
            chats = dict(get_user_chats(st.session_state.user_id))
            chat_title = chats.get(selected_id, "Chat")
            
            st.markdown(f"**Options for:** {chat_title}")

            new_name = st.text_input(
                "Rename Chat",
                value=chat_title
            )

            if st.button("Save Name"):
                rename_chat(selected_id, new_name)
                del st.session_state.menu_chat_id
                st.rerun()

            st.divider()

            if not st.session_state.confirm_delete:
                if st.button("Delete Chat", key="delete_chat_button"):
                    st.session_state.confirm_delete = True
                    st.rerun()
            else:
                st.warning("Are you sure you want to delete this chat?")

                col1, col2 = st.columns(2)

                if col1.button("Yes, Delete", key=f"confirm_delete_{selected_id}"):
                
                    delete_chat(selected_id)
                    folder_path = os.path.join("vector_store", f"chat_{selected_id}")
                    
                    if os.path.exists(folder_path):
                        shutil.rmtree(folder_path)
                
                    if st.session_state.current_chat == selected_id:
                        st.session_state.current_chat = None
                
                    st.session_state.menu_chat_id = None
                    st.session_state.confirm_delete = False
                    st.rerun()

                if col2.button("Cancel", key=f"cancel_delete_{selected_id}"):
                    st.session_state.confirm_delete = False
                    st.session_state.menu_chat_id = None
                    st.rerun()

    # ---------------- MAIN AREA ----------------

    if not st.session_state.current_chat:
        st.info("Create or select a chat.")
        return

    chat_id = st.session_state.current_chat
    
    if chat_id not in st.session_state.chat_language:
        db_lang = get_chat_output_language(chat_id)
        st.session_state.chat_language[chat_id] = db_lang or "en"
        
    # ---------------- FILE UPLOAD ----------------
    st.markdown("### Upload Document")
    uploaded_file = st.file_uploader(
        "Upload Document",
        type=["pdf", "docx", "txt"],
        key=f"uploader_{chat_id}"
    )
    
    upload_flag_key = f"upload_processed_{chat_id}"
    if uploaded_file is not None and upload_flag_key not in st.session_state:
        st.session_state[upload_flag_key] = True
    
        with st.spinner("Processing document..."):
            result = process_document(uploaded_file, chat_id)
    
        if result["status"] == "success":
            st.success("Document processed successfully.")
            documents = get_chat_documents(chat_id)
            doc_language = documents[-1][1]
            st.session_state.chat_language[chat_id] = doc_language
            set_chat_output_language(chat_id, doc_language)
            if result.get("renamed"):
                st.rerun()
    
        elif result["status"] == "duplicate":
            st.warning(result["message"])
    
        else:
            st.error(result["message"])
    
    if uploaded_file is None:
        st.session_state.pop(upload_flag_key, None)
        
    # ---------------- OUTPUT LANGUAGE SELECTOR ----------------
    selector_key = f"language_selector_{chat_id}"
    
    language_display_map = {
        "English": "en",
        "Hindi": "hi"
    }
    reverse_map = {v: k for k, v in language_display_map.items()}
    
    current_language = st.session_state.chat_language.get(chat_id, "en")
    
    if selector_key not in st.session_state:
        st.session_state[selector_key] = reverse_map.get(current_language, "English")
    
    selected_language_display = st.selectbox(
        "Output Language",
        options=["English", "Hindi"],
        key=selector_key
    )
    
    selected_language = language_display_map[selected_language_display]
    

    if selected_language != current_language:
        st.session_state.chat_language[chat_id] = selected_language
        set_chat_output_language(chat_id, selected_language)
    
        st.rerun()   # 🔥 IMPORTANT
        
    # ---------------- LOAD CHAT HISTORY ----------------
    messages = get_chat_messages(chat_id)
    st.markdown('<div class="chat-wrapper"><div class="chat-container">', unsafe_allow_html=True)
    for role, content in messages:
        if role == "user":
            with st.chat_message("user", avatar="👤"):
                st.markdown(content)
        else:
            with st.chat_message("assistant"):
                st.markdown(content)
    st.markdown('</div></div>', unsafe_allow_html=True)
    # ---------------- CHAT INPUT ----------------
    user_input = st.chat_input("Ask a question about your document...")
    
    if user_input:
    
        documents = get_chat_documents(chat_id)
    
        if not documents:
            with st.chat_message("assistant"):
                st.warning("Please upload at least one document before asking questions.")
        else:
            with st.chat_message("user", avatar="👤"):
                st.markdown(user_input)
    
            with st.chat_message("assistant"):
                with st.spinner("Processing..."):
    
                    chat_language = st.session_state.chat_language.get(chat_id, "en")
                    

                    
                    response = process_user_message(
                        chat_id,
                        user_input,
                        chat_language=chat_language
                    )
    
                st.markdown(response, unsafe_allow_html=False)
    
            st.rerun()
# =====================================================
# ROUTER
# =====================================================
if not st.session_state.authenticated:
    login_page()
else:
    chat_ui()