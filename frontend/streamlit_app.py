"""Streamlit document QA; all RAG work stays in the existing backend."""

from pathlib import Path
import sys

import streamlit as st

# Streamlit executes this file as a script; enable project package imports.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.ui_helpers import save_uploaded_pdf


def main() -> None:
    """Render explicit indexing, question answering and trusted source metadata."""
    st.set_page_config(page_title='Advanced RAG Document Intelligence', layout='wide')
    st.title('Advanced RAG Document Intelligence')
    st.write('Upload PDF documents and ask grounded questions with source citations.')
    st.session_state.setdefault('indexed_files', {})
    st.session_state.setdefault('latest_answer', None)

    with st.sidebar:
        st.header('Documents')
        uploads = st.file_uploader('Upload PDFs', type=['pdf'], accept_multiple_files=True)
        index_clicked = st.button('Index Documents', disabled=not uploads)
        if index_clicked and uploads:
            progress = st.progress(0)
            succeeded = chunks = skipped = 0
            for number, upload in enumerate(uploads, start=1):
                progress.progress((number - 1) / len(uploads),
                                  text=f'Indexing document {number} of {len(uploads)}...')
                try:
                    path = save_uploaded_pdf(upload.name, upload.getvalue(),
                                             PROJECT_ROOT / 'uploads', upload.type)
                    key = str(path)
                    from app.rag.pipeline import index_pdf

                    result = index_pdf(path)
                    st.session_state.indexed_files[key] = {'filename': path.name, **result}
                    if result['status'] == 'already_indexed':
                        skipped += 1
                    else:
                        succeeded += 1
                        chunks += result['chunks']
                except Exception:
                    # Raw exceptions may contain private paths, payloads or settings.
                    st.error(f'Document {number} could not be indexed. Check that it is a '
                             'nonempty, readable text PDF and retry.')
            progress.progress(1.0, text='Indexing complete')
            st.success(f'{succeeded} documents indexed successfully. {chunks} chunks indexed.')
            if skipped:
                st.info(f'{skipped} documents already exist in the persistent index; skipped.')
        st.subheader('Indexed this session')
        if not st.session_state.indexed_files:
            st.caption('No documents indexed this session. Existing indexed documents remain searchable.')
        for record in st.session_state.indexed_files.values():
            st.text(f"{record['filename']} — {record['pages']} pages · {record['chunks']} chunks")
        st.header('Retrieval')
        mode_label = st.selectbox('Retrieval Mode', ['Basic', 'Advanced (Multi-Query + RRF)'])
        retrieval_mode = 'basic' if mode_label == 'Basic' else 'advanced'
        top_k = st.slider('Top-K passages', min_value=1, max_value=20, value=5)

    st.subheader('Ask your documents')
    with st.form('question_form'):
        question = st.text_input('Question', placeholder='What are the main ideas in these documents?')
        ask_clicked = st.form_submit_button('Ask')
    if ask_clicked:
        st.session_state.latest_answer = None
        if not question.strip():
            st.warning('Enter a question before asking.')
        else:
            try:
                with st.spinner('Searching documents and generating answer...'):
                    from app.rag.generation import answer_question

                    result = answer_question(question.strip(), top_k=top_k, retrieval_mode=retrieval_mode)
                st.session_state.latest_answer = {'question': question.strip(), 'result': result}
            except Exception:
                st.error('Answer generation is temporarily unavailable. Please retry. '
                         'Ensure documents are indexed and local Gemini configuration is set.')
    latest = st.session_state.latest_answer
    if latest is not None:
        st.caption('Question')
        st.text(latest['question'])
        st.subheader('Answer')
        if latest['result'].get('retrieval_info', {}).get('expansion_status') == 'original_only_fallback':
            st.info('Query expansion was unavailable. Retrieval used the original question only.')
        st.markdown(latest['result']['answer'], unsafe_allow_html=False)
        st.subheader('Sources')
        sources = latest['result']['sources']
        if not sources:
            st.info('No source passages were retrieved.')
        for source in sources:
            st.text(f"[{source['source_number']}] {source['filename']} — "
                    f"Page {source['page_number']} — Chunk {source['chunk_index']}")
            with st.expander(f"Source [{source['source_number']}] details"):
                st.text(f"Document ID: {source['document_id']}")
        if sources:
            st.caption('Sources are supplied evidence; generated claims are not independently verified.')


if __name__ == '__main__':
    main()
