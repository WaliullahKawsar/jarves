import json
import logging
from pathlib import Path
from typing import List, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from config import(
LEARNING_DATA_DIR,
CHATS_DATA_DIR,
VECTOR_STORE_DIR,
EMBEDDING_MODEL ,
CHUNK_SIZE ,
CHUNK_OVERLAP)


logger = logging.getLogger("J.A.R.V.I.S")

class VectorStoreService:
  def __init__(self):
    self.embeddings = HuggingFaceEmbeddings(
      model_name=EMBEDDING_MODEL, 
      model_kwargs={"device": "cpu"}
    )
    
    self.text_splitter = RecursiveCharacterTextSplitter(
      chunk_size=CHUNK_SIZE,
      chunk_overlap=CHUNK_OVERLAP,
    )

    self.vector_store: Optional[FAISS] = None


  def load_learing_data(self) -> List[Document]:
    documents = []
    for file in list(LEARNING_DATA_DIR.glob("*.txt")):
      try:
        with open(file, "r", encoding="utf-8") as f:
          content = f.read().strip()
          if content:
            documents.append(Document(
              page_content=content,
              metadata={"source": str(file)}
            ))
      except Exception as e:
        logger.error(f"Error loading learning data file from {file}: {e}")
    return documents
  
  def load_chat_history(self) -> List[Document]:
    documents = []
    for file in list(CHATS_DATA_DIR.glob("chat_*.json")):
    
      try:
        with open(file, "r", encoding="utf-8") as f:
          chat_data = json.load(f)
        messages = chat_data.get("messages",[])

        content = "\n".join([
          f"User: {msg.get('content','')}" if msg.get("role") == "user" else f"Assistant: {msg.get('content','')}" for msg in messages
        ])
        if content.strip():
          documents.append(Document(
            page_content=content,
            metadata={"source": str(file)}
          ))
      except Exception as e:
        logger.warning(f"Could not load data file from {file}: {e}")
    return documents
  
  def load_vector_store(self) -> Optional[FAISS]:
    return self.vector_store

  def create_vector_store(self)-> FAISS:
    learning_docs = self.load_learing_data()
    chat_docs = self.load_chat_history()
    all_docs = learning_docs + chat_docs

    if not all_docs:
      self.vector_store = FAISS.from_texts(
        ["No learning data or chat history available."],self.embeddings)
    else:
      texts = self.text_splitter.create_documents([doc.page_content for doc in all_docs])
      self.vector_store = FAISS.from_documents(texts,self.embeddings)
    self.save_vector_store()
    return self.vector_store
  
  def save_vector_store(self):
    if self.vector_store:
      try:
        self.vector_store.save_local(str(VECTOR_STORE_DIR))
      except Exception as e:
        logger.error(f"Failed to save vector store: {e}")

  def get_retriever(self, k: int = 10):
    if not self.vector_store:
      raise RuntimeError("Vector store not initialized. Call create_vector_store() first.")
    return self.vector_store.as_retriever(search_kwargs={"k": k})
