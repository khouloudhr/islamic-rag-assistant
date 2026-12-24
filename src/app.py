"""Streamlit demo: streamlit run src/app.py"""
import streamlit as st

from answer import ask, cited_numbers
from search import DOCS, language

st.set_page_config(page_title="Islamic Knowledge Assistant", page_icon="📖")
st.title("📖 Islamic Knowledge Assistant")
st.caption("Answers come only from the Quran, Sahih al-Bukhari, Sahih Muslim and "
           "the Seerah of Ibn Hisham. This is a study project, not a source of "
           "fatwas: ask a qualified scholar about your own situation.")


def block(text, lang):
    """Right-to-left display for Arabic text."""
    if lang == "ar":
        return f'<div dir="rtl" style="text-align:right">{text}</div>'
    return text


question = st.text_input("Ask a question in English or Arabic",
                         placeholder="Can a traveller fast in Ramadan?")
if st.button("Ask") and question.strip():
    with st.spinner("Searching the sources..."):
        try:
            answer, sources = ask(question.strip())
        except Exception as error:
            st.error(f"The language model did not answer. Try again in a minute. ({str(error)[:150]})")
            st.stop()
    st.markdown(block(answer, language(question)), unsafe_allow_html=True)
    cited = cited_numbers(answer)
    st.subheader("Sources")
    shown = [s for s in sources if s[0] in cited]
    if not shown:
        st.write("No passage was used.")
    for n, doc_id, source in shown:
        doc = DOCS[doc_id]
        with st.expander(f"[{n}] {source}"):
            st.markdown(block(doc["text"], doc["lang"]), unsafe_allow_html=True)
            st.caption(f"id: {doc_id}")
