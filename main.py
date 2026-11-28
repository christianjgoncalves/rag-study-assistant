import rag
import llm
from sentence_transformers import SentenceTransformer

def main():
    CHUNK_LENGTH = 800
    CHUNK_OVERLAP = 100
    TOP_K = 3
    
    path = input("Caminho do arquivo pdf: ")
    text = rag.load_pdf(path)
    chunks_list = rag.split_into_chunks(text, CHUNK_LENGTH, CHUNK_OVERLAP)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = rag.generate_embeddings(chunks_list, model)
    index = rag.index_faiss(embeddings)

    question = ""
    while True:
        question = input("Escreva uma pergunta ('sair' para parar): ")
        if question == "": continue
        if question.lower() == "sair":
            print("Encerrando programa...")
            break
        
        relevant_chunks = rag.search_relevant_chunks(question, index, chunks_list, model, TOP_K)
        prompt = llm.create_prompt(question, relevant_chunks)
        
        print(llm.call_llm(prompt))
    
    
if __name__ == "__main__":
    main()