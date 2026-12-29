import streamlit as st
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

load_dotenv()

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #1e293b);
    color: #ffffff;
}

h1, h2, h3 {
    color: #e2e8f0 !important;
}

.stApp p {
    color: #cbd5e1;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
}
section[data-testid="stSidebar"] {
    background-color: #1e293b;
}

section[data-testid="stSidebar"] h2 {
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)
client = genai.Client()

pdf_path = "Python_Interview_Preparation.pdf"
reader = PdfReader(pdf_path)

docs = []
for page_idx, page in enumerate(reader.pages, start=1):
    page_text = (page.extract_text() or "").strip()
    if page_text:
        docs.append({"page": page_idx, "text": page_text})

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""],
)

chunks = []
for d in docs:
    for c in splitter.split_text(d["text"]):
        chunks.append({"page": d["page"], "text": c})

chunk_texts = [c["text"] for c in chunks]

# 1. Dense index (cosine similarity via L2-normalized vectors + Inner Product)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedding_model.encode(chunk_texts, normalize_embeddings=True).astype("float32")

index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

# 2. Lexical index (BM25)
tokenized_chunks = [t.lower().split() for t in chunk_texts]
bm25 = BM25Okapi(tokenized_chunks)

def hybrid_retrieve(query: str, top_k: int = 5, candidates: int = 15):
    q_emb = embedding_model.encode([query], normalize_embeddings=True).astype("float32")
    _, vec_idx = index.search(q_emb, min(candidates, len(chunks)))

    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_idx = np.argsort(bm25_scores)[::-1][:candidates]

    # Reciprocal Rank Fusion (RRF)
    rrf = {}
    k_rrf = 60
    for rank, idx in enumerate(vec_idx[0]):
        if idx != -1:
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (k_rrf + rank + 1)
    for rank, idx in enumerate(bm25_idx):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (k_rrf + rank + 1)

    ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [chunks[i] for i, _ in ranked]

question = st.text_input("\nAsk Cognisense a question: ")
retrieved = hybrid_retrieve(question, top_k=5)

retrieved_context = "\n\n".join(
    f"[Page {r['page']}] {r['text']}" for r in retrieved
)



prompt = f"""You are Cognisense, an intelligent PDF research assistant.
Answer the user's question using ONLY the provided context.
Cite page numbers like [Page X] when possible.
If the answer is not in the context, say:
"I couldn't find this information in the uploaded document."

Context:
{retrieved_context}

Question:
{question}

Answer:
"""

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
)

st.title("Cognisense")
st.subheader("AI-Powered PDF Research Assistant")

st.markdown(f"""
<div style="background-color:#334155; padding:15px; border-radius:10px; margin:10px 0;">
<b> You asked:</b><br>{question}
</div>

<div style="background-color:#1e293b; padding:15px; border-radius:10px; margin:10px 0;">
<b>🤖 Cognisense:</b><br>{response.text}
</div>
""", unsafe_allow_html=True)

with st.expander("📚 View Sources"):
    for i, source in enumerate(retrieved, start=1):
        st.markdown(
            f"""
            <div style="background-color:#1e293b; padding:15px;
                        border-radius:10px; margin-bottom:10px;">
                <b>📄 Source {i} — Page {source['page']}</b>
                <p>{source['text']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )