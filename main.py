import sys
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

load_dotenv()

sys.stdout.reconfigure(encoding="utf-8")

# loading

loader = DirectoryLoader(
    path=r"D:\ML\GenAI\Dharm\Small Projects🛠️🛠️🔧\DocuRAG📃\Data",
    glob="*.pdf",
    loader_cls=PyPDFLoader,
    show_progress=True
)

docs = loader.load()

print("Total Pages : ",len(docs))

for doc in docs:
    print(doc.page_content)

# Splitting

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chunks = splitter.split_documents(docs)

print("Total Chunks:", len(chunks))

for chunk in chunks:
    print(chunk.page_content)
    print(chunk.metadata)

# Embedding & Vecor store
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

embedding =  HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

vector_store =FAISS.from_documents(chunks,embedding)
vector_store.save_local("faiss_index")


vector_store = FAISS.load_local("faiss_index",embedding,allow_dangerous_deserialization=True)

query = "What is the support payment cap?"
results = vector_store.similarity_search(query, k=4)
print("----------------------------------------------------")

for i, doc in enumerate(results):
    print(f"\n--- Chunk {i+1} ---")
    print(doc.page_content)
    print(doc.metadata)








# testing local model

llm = ChatOpenAI(
    model=os.getenv("FREELLM_MODEL"),
    api_key=os.getenv("FREELLM_API_KEY"),
    base_url=os.getenv("FREELLM_BASE_URL"),
    temperature=0
)