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


# Splitting

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chunks = splitter.split_documents(docs)

print("Total Chunks:", len(chunks))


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

for i, doc in enumerate(results):
    print(f"\n--- Chunk {i+1} ---")
    print(doc.page_content)
    print(doc.metadata)


# Let's check it

llm = ChatOpenAI(
    model=os.getenv("FREELLM_MODEL"),
    api_key=os.getenv("FREELLM_API_KEY"),
    base_url=os.getenv("FREELLM_BASE_URL"),
    temperature=0
)

from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate(template="""
    Answer only from the context below.
    If the answer is not in the context, say "I don't know".
    {context}

    Question: {Questions}
    """,
    input_variables=["context", "Questions"]
)

question = "What is the document about?"
context = "\n\n".join(doc.page_content for doc in results)

chain = prompt | llm
response = chain.invoke({"context": context, "Questions": question})
print("----------------ANSWER-----------------")
print(response.content)