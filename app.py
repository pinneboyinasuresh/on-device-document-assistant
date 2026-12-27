import streamlit as st
from rag import Assistant

@st.cache_resource
def load(mode):
    return Assistant("doc.pdf", retrieval=mode)

st.title("On-device document assistant")
st.caption("Runs on this laptop. Your document and questions stay here.")
mode = st.sidebar.selectbox("Retrieval", ["hybrid", "bm25"])
q = st.text_input("Ask a question about the document")
if q:
    answer, hits, secs = load(mode).ask(q)
    st.write(answer)
    st.caption(f"{secs:.1f} seconds")
    for h in hits:
        with st.expander(f"Passage from page {h['page']}"):
            st.write(h["text"])
