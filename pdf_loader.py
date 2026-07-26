# Data Ingestion to Vector DB pipeline

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
 

#Read pdf files
def parse_pdfs(pdf_directory):
    pdf_docs = []
    pdf_dir = Path(pdf_directory)

    pdf_files = list(pdf_dir.glob("**/*.pdf"))

    print(f"Found {len(pdf_files)} PDF files in {pdf_directory}")

    
    for pdf_file in pdf_files:
        print("Procesing PDF Files: ", pdf_file)
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()

            for doc in documents:
                doc.metadata["source"] = pdf_file.name
                doc.metadata["type"] = "pdf"

            pdf_docs.extend(documents)
            
            print(f" Loaded {len(documents)} pages from {pdf_file.name}")
        
        except Exception as e:
            print(f"Error loading {pdf_file.name}: {e}")

    # print(pdf_docs)
    return pdf_docs


# Splitting the documents into smaller chunks

def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        length_function = len,
        keep_separator = ["\n\n", "\n", " ", ""]
    )
    split_docs = text_splitter.split_documents(documents)
    if split_docs:
        print(f"Split {len(documents)} documents into {len(split_docs)} chunks.")
    return split_docs

# Embeddings ( Convert Text to Vector representation ) and store in Vector DB


import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import uuid
from typing import List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity



class EmbeddingManager:

    def __init__(self,model_name:str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()  # Load the model during initialization

    def _load_model(self):
        try:
            print(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print("Model loaded successfully. Embedding dimension:", self.model.get_sentence_embedding_dimension())
        except Exception as e:
            print(f"Error loading model {self.model_name}: {e}")
            raise

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model is not loaded. Please check the model loading process.")
        try:
            embeddings = self.model.encode(texts, show_progress_bar=True)
            return embeddings
        except Exception as e:
            print(f"Error generating embeddings: {e}")
            raise

    ## Initialize embedding manager

embedding_manager = EmbeddingManager()



# Vector Store

class VectorStore:

    def __init__(self, collection_name:str = "pdf_collection", persist_directory:str = "./vector_store"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.collection = None
        self.client = None
        self._initialize_vector_store()

    def _initialize_vector_store(self):
        try:
            print(f"Initializing ChromaDB client with persist directory: {self.persist_directory}")
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "PDF documents for RAG"})
            
            print(f"Vector store initialized successfully. Collection name: {self.collection_name}")
            print(f"Existing documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise

    
    def add_documents(self,documents: List[Any], embeddings: np.ndarray):

        # Add documents to vector store

        if len(documents) != len(embeddings):
            raise ValueError("The number of documents and embeddings must match.")
        
        print(f"Adding {len(documents)} documents to the vector store.")

        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)

            metadatas.append(metadata)

            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        try:
            self.collection.add(
                ids=ids,
                metadatas=metadatas,
                documents=documents_text,
                embeddings=embeddings_list
            )
            print(f"Successfully added {len(documents)} documents to the vector store.")
            print(f"Total documents in collection after addition: {self.collection.count()}")
        except Exception as e:
            print(f"Error adding documents to vector store: {e}")
            raise


class RagRetriever:

    def __init__(self,vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
    
    def retrieve(self, query: str, top_k: int = 5,score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        print(f"Retrieving documents for query: '{query}' with top_k={top_k} and score_threshold={score_threshold}")

        query_embedding = self.embedding_manager.generate_embeddings([query])[0]
        try:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k
            )

            retrieved_docs = []

            if results['documents'] and results['documents'][0]:
                documents = results['documents'][0]
                metadatas = results['metadatas'][0]
                distances = results['distances'][0]
                ids = results['ids'][0]

                for i,(doc_id,document,metadata,distance) in enumerate(zip(ids,documents,metadatas,distances)):
                    score = 1 - distance
                    if score >= score_threshold:
                        retrieved_docs.append({
                            "id": doc_id,
                            "document": document,
                            "metadata": metadata,
                            "score": score
                        })
                    else:
                        print(f"Document {doc_id} filtered out due to low score: {score:.4f}")

        except Exception as e:
            print(f"Error retrieving documents: {e}")

        return retrieved_docs


from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(api_key=groq_api_key, model_name="llama-3.1-8b-instant", temperature=0.2, max_tokens=1024)

def rag_simple(query,retriever,llm,top_k=3):
    results = retriever.retrieve(query, top_k=top_k)
    context = "\n\n".join([f"Document {i+1}:\n{doc['document']}" for i, doc in enumerate(results)])
    prompt = f"Answer the following question based on the provided context:\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    
    response = llm.invoke([prompt.format(context=context, query=query)])
    return response.content




if __name__ == "__main__":
    docs = parse_pdfs("./data")
    chunks = split_documents(docs)
    print(f"Total chunks created: {len(chunks)}")

    texts = [doc.page_content for doc in chunks]
    # print(texts[:2])  # Print the first two text chunks

    embeddings = embedding_manager.generate_embeddings(texts)
    vector_store = VectorStore()
    vector_store.add_documents(chunks, embeddings)
    rag_retriever = RagRetriever(vector_store, embedding_manager)
    retrieved_results = rag_retriever.retrieve("What is Issue SQL calls to access the IMS database?")
    print(f"Retrieved {len(retrieved_results)} documents for the query.")
    print("Retrieved Documents:")
    for doc in retrieved_results:
        print(f" - {doc['document'][:100]}... (Score: {doc['score']:.4f})")
    
    answer = rag_simple("What is Issue SQL calls to access the IMS database?", rag_retriever, llm)
    print("Answer from RAG system:")
    print(answer)
