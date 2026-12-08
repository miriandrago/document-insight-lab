"""Streamlit UI for evidence-first document analysis."""
from pathlib import Path
import streamlit as st
from src.core import LocalRetriever, load_passages, build_prompt, extractive_answer
from src.llm import generate_local

st.set_page_config(page_title='Document Insight Lab', page_icon='📚', layout='centered')
st.title('Document Insight Lab')
st.caption('Original educational portfolio project · local text retrieval with optional local LLM')
st.info('Use sample files or your own non-sensitive .txt/.md documents. No file content is uploaded to a remote API by this app.')
folder = st.text_input('Document directory', value='examples')
question = st.text_area('Ask a question', value='How does the example team review operational risk?')
mode = st.radio('Answer mode', ['Evidence only (no LLM)', 'Local Ollama generation'], horizontal=True)
model = st.text_input('Local Ollama model', value='llama3.2') if mode.startswith('Local') else None
if st.button('Analyze documents', type='primary'):
    try:
        passages = load_passages(Path(folder))
        matches = LocalRetriever(passages).search(question)
        if not matches:
            st.warning('No relevant evidence found. Try a more specific question.')
        else:
            if model:
                st.subheader('Generated synthesis (verify against evidence)')
                st.write(generate_local(build_prompt(question, matches), model=model))
            st.subheader('Evidence and traceable passages')
            st.text(extractive_answer(matches))
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(str(exc))
st.divider()
st.caption('Not designed for confidential documents or production decision-making. Generated responses can be wrong; verify against cited passages.')
