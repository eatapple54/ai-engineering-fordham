import zipfile
from pathlib import Path
import pandas as pd
import json
from docx import Document
import os
from io import BytesIO
import re
import tiktoken
import litellm
import numpy as np
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

# Embedding

def embed_texts(texts, model = 'text-embedding-3-small', batch_size = 128):
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = litellm.embedding(model = model, input = batch)
        vectors.extend([d['embedding'] for d in resp['data']])

    return np.array(vectors, dtype = np.float32)

@st.cache_resource
def embed(vector_path: str = 'temp/hw5_embeddings.npy', record_path: str = 'temp/hw5_records.json'):

    if os.path.exists(vector_path) and os.path.exists(record_path):
        emb = np.load(vector_path).astype(np.float32)

        with open(record_path, 'r', encoding = 'utf-8') as f:
            chunk_records = json.load(f)

        index = {
            'vectors': emb,
            'record': chunk_records,
        }

    if not (os.path.exists(vector_path) and os.path.exists(record_path)):
        raise FileNotFoundError(
            f'Missing files:\n{vector_path}\n{record_path}'
        )

    return index

# Retrieval

def retrieve(question: str, index: dict, top_k: int = 5, model: str = 'text-embedding-3-small'):
    resp = litellm.embedding(model=model, input=[question])
    q = np.array(resp['data'][0]['embedding'], dtype = np.float32)
    q = q / (np.linalg.norm(q) + 1e-12)

    sims = index['vectors'] @ q
    top_idx = np.argsort(-sims)[:top_k]

    results = []
    for i in top_idx:
        rec = index['record'][int(i)]
        results.append({
            'score': float(sims[int(i)]),
            **rec,
        })
    
    return results


# Generate

def generate(query: str, index: dict, top_k: int = 5):
    results = retrieve(query, index, top_k)
    context = " ".join(r['text'] for r in results)

    sys_prompt = '''
    You are a RAG assistant.
    Generate answers based on the query and the context.
    The query and the context are related to information from Fordham website.
    If the answer is not included in the context, please search for Fordham website to find the answer.
    '''

    user_prompt = f'''
        Question: {query}
        Context: {context}
        Answer:
    '''
    resp = litellm.completion(
        model = 'gpt-5-mini',
        messages = [{
                'role': 'system',
                'content': sys_prompt
            },
            {
                'role': 'user',
                'content': user_prompt
            }],
    )

    return resp.choices[0].message.content


# RAG

def rag(question):
    index = embed()
    ans = generate(question, index)
    return ans

st.title('Fordham RAG Assistant')


index = embed()

if 'qa_list' not in st.session_state:
    st.session_state.qa_list = []

question = st.text_input('Ask a question about Fordham: ')

if question:
    with st.spinner('Thinking...'):
        answer = generate(question, index)

    st.session_state.qa_list.append((question, answer))

for q, a in st.session_state.qa_list:
    st.markdown(f"**Q:** {q}")
    st.markdown(f"**A:** {a}")
    st.markdown("---")
