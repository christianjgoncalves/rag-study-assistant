from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def split_into_chunks(text, length=800, overlap=100):
    chunks_list = []
    start = 0
    while start < len(text):
        end = start + length
        chunks_list.append(text[start:end])
        start += length - overlap
    return chunks_list


def generate_embeddings(chunks_list, model):
    embeddings = model.encode(chunks_list)
    return embeddings


def index_faiss(embeddings):
    embeddings = np.array(embeddings).astype("float32")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def search_relevant_chunks(question, index, chunks_list, model, top_k=3):
    question_embedding = model.encode([question]).astype("float32")
    distances, indexes = index.search(question_embedding, top_k)
    relevant_chunks = [chunks_list[i] for i in indexes[0]]
    return relevant_chunks
