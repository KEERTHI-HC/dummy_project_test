import os
from typing import List, Optional

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

class RAGFramework:
    """
    A unified framework for Retrieval-Augmented Generation (RAG) using LangChain and Ollama.
    """
    def __init__(
        self,
        llm_model: str = "qwen2.5:0.5b",
        embedding_model: str = "nomic-embed-text",
        persist_directory: str = "./chroma_db"
    ):
        """
        Initialize the RAG framework with LLM and embedding models.
        """
        self.llm = ChatOllama(model=llm_model, temperature=0)
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.persist_directory = persist_directory
        self.vector_store = None
        self.retriever = None

    def ingest_directory(self, directory_path: str, glob_pattern: str = "**/*.txt"):
        """
        Load text documents from a directory, split them into chunks, and store them in the vector database.
        """
        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"Directory {directory_path} not found.")

        print(f"Loading documents from {directory_path}...")
        loader = DirectoryLoader(directory_path, glob=glob_pattern, loader_cls=TextLoader)
        docs = loader.load()
        
        if not docs:
            print("No documents found to ingest.")
            return

        print(f"Loaded {len(docs)} document(s). Splitting text...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True
        )
        splits = text_splitter.split_documents(docs)
        
        print(f"Created {len(splits)} chunk(s). Building vector store in {self.persist_directory}...")
        self.vector_store = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        print("Vector store created successfully.")

    def load_existing_vector_store(self):
        """
        Load an existing vector store from the configured persistence directory.
        """
        if os.path.exists(self.persist_directory):
            print(f"Loading existing vector store from {self.persist_directory}...")
            self.vector_store = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
            self.retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            )
            print("Loaded existing vector store.")
        else:
            print("No existing vector store found.")

    def run_query(self, query: str) -> str:
        """
        Query the RAG system and generate an answer using the LLM and retrieved context.
        """
        if not self.retriever:
            raise ValueError("Retriever not initialized. Call ingest_directory() or load_existing_vector_store() first.")

        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer the question. "
            "If you don't know the answer, say that you don't know. "
            "Use three sentences maximum and keep the answer concise."
            "\n\n"
            "{context}"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])

        question_answer_chain = create_stuff_documents_chain(self.llm, prompt)
        rag_chain = create_retrieval_chain(self.retriever, question_answer_chain)

        print(f"Thinking...")
        response = rag_chain.invoke({"input": query})
        return response["answer"]

if __name__ == "__main__":
    # Example usage script
    rag = RAGFramework(llm_model="qwen2.5:0.5b", embedding_model="nomic-embed-text")

    # To test locally, uncomment the lines below and provide a directory with text files:
    
    # 1. Setup sample document
    # os.makedirs("sample_knowledge", exist_ok=True)
    # with open("sample_knowledge/info.txt", "w") as f:
    #     f.write("A Retrieval-Augmented Generation (RAG) architecture combines a retriever and an LLM.")
    # 
    # 2. Ingest the text
    # rag.ingest_directory("sample_knowledge")
    
    # 3. Query the system
    # answer = rag.run_query("What does a RAG architecture do?")
    # print(f"Answer: {answer}")
