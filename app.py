import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
import tempfile
import os

st.set_page_config(page_title="Document Question Answering System (RAG)", layout="wide")

# ---------- Animated ocean wave background ----------
st.markdown("""
<style>
@keyframes waveMove1 { 0% { transform: translateX(0); } 100% { transform: translateX(-50%); } }
@keyframes waveMove2 { 0% { transform: translateX(-50%); } 100% { transform: translateX(0); } }

.ocean-header {
    height: 220px;
    border-radius: 16px;
    background: linear-gradient(180deg, #0C447C 0%, #185FA5 40%, #0F6E56 100%);
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 24px;
}
.ocean-header svg { position: absolute; bottom: -10px; left: 0; width: 200%; }
.wave1 { height: 70px; animation: waveMove1 7s linear infinite; }
.wave2 { height: 55px; animation: waveMove2 5s linear infinite; }
.wave3 { height: 40px; animation: waveMove1 4s linear infinite; }
.ocean-title {
    font-size: 28px;
    font-weight: 600;
    color: #ffffff;
    position: relative;
    z-index: 2;
    text-align: center;
}
</style>

<div class="ocean-header">
    <svg class="wave1" viewBox="0 0 800 100" preserveAspectRatio="none">
        <path d="M0,50 C150,90 250,10 400,50 C550,90 650,10 800,50 L800,100 L0,100 Z" fill="#5DCAA5" opacity="0.35"></path>
    </svg>
    <svg class="wave2" viewBox="0 0 800 100" preserveAspectRatio="none">
        <path d="M0,60 C150,20 250,90 400,60 C550,20 650,90 800,60 L800,100 L0,100 Z" fill="#9FE1CB" opacity="0.3"></path>
    </svg>
    <svg class="wave3" viewBox="0 0 800 100" preserveAspectRatio="none">
        <path d="M0,55 C150,15 250,85 400,55 C550,15 650,85 800,55 L800,100 L0,100 Z" fill="#04342C" opacity="0.5"></path>
    </svg>
    <p class="ocean-title">📄 Document Question Answering System (RAG)</p>
</div>
""", unsafe_allow_html=True)
# ------------------------------------------------------

st.subheader("Upload a PDF file")
uploaded_file = st.file_uploader("Drag and drop file here", type=["pdf"], label_visibility="collapsed")

if uploaded_file is not None:
    st.success("PDF Uploaded Successfully!")

    @st.cache_resource
    def setup_rag(file_name):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        pipe = pipeline("text2text-generation", model="google/flan-t5-large", max_length=512)
        llm = HuggingFacePipeline(pipeline=pipe)

        os.remove(tmp_path)
        return retriever, llm

    with st.spinner("Processing PDF... (first run downloads the model, may take a minute)"):
        retriever, llm = setup_rag(uploaded_file.name)

    question = st.text_input("Ask a question about the document:")

    if question:
        with st.spinner("Generating answer..."):
            docs = retriever.invoke(question)
            context = "\n\n".join(
                [f"[Page {d.metadata.get('page', '?')}] {d.page_content}" for d in docs]
            )
            prompt = f"""
            Answer the question based only on the context below.
            If the answer is not in the context, say "I don't know based on the document."

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
            response = llm.invoke(prompt)

            st.subheader("✅ Answer:")
            st.write(response)

            pages_used = sorted(set(d.metadata.get("page", "?") for d in docs))
            pages_display = ", ".join(str(p + 1) if isinstance(p, int) else str(p) for p in pages_used)
            st.caption(f"📌 Source page(s): {pages_display}")

            st.subheader("📚 Retrieved Chunks:")
            for i, doc in enumerate(docs, 1):
                page_num = doc.metadata.get("page", "?")
                page_display = page_num + 1 if isinstance(page_num, int) else page_num
                st.markdown(f"**Chunk {i} — Page {page_display}:**")
                st.write(doc.page_content)
                st.write("------")