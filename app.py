import os
import streamlit as st
import google.generativeai as genai
from rag_build import build_faiss_index, get_context

# --- Gemini API setup ---
genai.configure(api_key="AIzaSyCmHF_9V7gDxGl5HW3G2eBDFBoWaTMJBRE")
model = genai.GenerativeModel("gemini-2.5-flash")

# --- Streamlit UI ---
st.set_page_config(page_title="Pediatric MCQ Assistant", page_icon="🩺")
st.title("👨‍⚕️ Pediatric AI")
st.write(
    "Ask any MCQ from 'Basis of Pediatrics (10th Edition)' and get the correct answer with short reasoning."
)

# --- Check & Build FAISS index ---
if not os.path.exists("faiss_index.pkl"):
    st.info("FAISS index not found. Building index from book...")
    build_faiss_index("book.txt")  # replace with your book txt path

# --- Load context function ---
def get_book_context(query):
    return get_context(query)

# --- User Input ---
user_question = st.text_area("🧠 Enter your MCQ or Question:")

if st.button("Get Answer"):
    if user_question.strip():
        with st.spinner("Analyzing book content..."):
            context = get_book_context(user_question)

        # --- Refined Prompt ---
        prompt = f"""
You are a senior Professor of Pediatrics referencing the book 
"Basis of Pediatrics (10th Edition)" by Pervez Akbar Khan.

Use the provided book extract (not visible to user) to identify the correct answer. 
Your response must strictly follow this structure:

1️⃣ Correct Answer: [State only the correct option or short factual answer]
2️⃣ Explanation: [Provide a concise 1–1.5 line academic explanation]

Avoid unnecessary details, markdowns, or speculation.

📖 Book Extract (for internal use only):
{context}

Question:
{user_question}

Final Answer:
"""

        # --- Generate Response ---
        response = model.generate_content(prompt)
        st.success(response.text)
    else:
        st.warning("Please enter a question first.")
