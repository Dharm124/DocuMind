import os
import sys
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

sys.stdout.reconfigure(encoding="utf-8")

import logging 
logging.basicConfig(Level=logging.INFO , format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
# i don't know why we use this logging untill i don't aware about it , and now i know it

# Untill this , i only wrote direct codes but now i am shift to block of codes 
# if i will make functions for particular process or tasks so it would be easy to use and debug ...

# LLM Evaluation 


load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

def llm_connections():
    apikey = os.getenv("FREELLM_API_KEY")
    baseurl = os.getenv("FREELLM_BASE_URL")
    model = os.getenv("FREELLM_MODEL", "auto:fast")

    if not apikey:
        logger.error("FREELLM_API_KEY is not set")
        return None

    if not baseurl:
        logger.error("FREELLM_BASE_URL is not set")
        return None

    try:
        llm = ChatOpenAI(
            model=model,
            api_key=apikey,
            base_url=baseurl,
            temperature=0
        )

        response = llm.invoke("Hello Buddy")
        logger.info("LLM connection successful")
        return llm

    except Exception as exc:
        logger.error("LLM connection failed: %s", exc)
        return None


data_dir = Path(os.getenv("DATA_DIR", "Data"))   # Uses "Data" from .env, or default "Data"
vector_dir = Path(os.getenv("VECTOR_STORE_DIR", "faiss_index"))  # Uses "faiss_index" from .env
chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))  # Uses 1000 from .env
embedding_model = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")  # Uses model from .env      

    






# loader = DirectoryLoader(
#     path=r"D:\ML\GenAI\Dharm\Small Projects🛠️🛠️🔧\DocuRAG📃\Data",
#     glob="*.pdf",
#     loader_cls=PyPDFLoader,
#     show_progress=True
# )

# docs = loader.load()

# print("Total Pages : ",len(docs))


# # Splitting

# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_experimental.text_splitter import SemanticChunker

# splitter = RecursiveCharacterTextSplitter(
#     chunk_size=1000,
#     chunk_overlap=100
# )

# chunks = splitter.split_documents(docs)

# print("Total Chunks:", len(chunks))


# # Embedding & Vecor store
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS

# embedding =  HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2",
#     model_kwargs={"device": "cpu"}
# )

# vector_store =FAISS.from_documents(chunks,embedding)
# vector_store.save_local("faiss_index")


# vector_store = FAISS.load_local("faiss_index",embedding,allow_dangerous_deserialization=True)

# query = "What is the support payment cap?"
# results = vector_store.similarity_search(query, k=4)

# for i, doc in enumerate(results):
#     print(f"\n--- Chunk {i+1} ---")
#     print(doc.page_content)
#     print(doc.metadata)


# # Let's check it

# llm = ChatOpenAI(
#     model=os.getenv("FREELLM_MODEL"),
#     api_key=os.getenv("FREELLM_API_KEY"),
#     base_url=os.getenv("FREELLM_BASE_URL"),
#     temperature=0
# )

# from langchain_core.prompts import PromptTemplate

# prompt = PromptTemplate(template="""
#     Answer only from the context below.
#     If the answer is not in the context, say "I don't know".
#     {context}

#     Question: {Questions}
#     """,
#     input_variables=["context", "Questions"]
# )

# question = "What is the document about?"
# context = "\n\n".join(doc.page_content for doc in results)

# chain = prompt | llm
# response = chain.invoke({"context": context, "Questions": question})
# print("----------------ANSWER-----------------")
# print(response.content)