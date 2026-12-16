import os
import sys
import logging
import warnings
from pathlib import Path
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

data_dir = Path(os.getenv("DATA_DIR", "Data"))
vector_dir = Path(os.getenv("VECTOR_STORE_DIR", "faiss_index"))
chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
embedding_model = os.getenv("EMBEDDING_MODEL")        

apikey = os.getenv("API_KEY")
baseurl = os.getenv("BASE_URL")
model = os.getenv("MODEL", "auto:fast")

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

for noisy_logger in (
    "httpx",
    "httpcore",
    "huggingface_hub",
    "sentence_transformers",
    "transformers",
    "urllib3",
):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)

warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*langchain-community.*",
)
# i don't know why we use this logging untill i don't aware about it , and now i know it

# Untill this , i only wrote direct codes but now i am shift to block of codes 
# if i will make functions for particular process or tasks so it would be easy to use and debug ...

# LLM Evaluation 

def llm_connections():

    if not apikey:
        logger.error("API_KEY is not set")
        return None

    if not baseurl:
        logger.error("BASE_URL is not set")
        return None

    try:
        llm = ChatOpenAI(
            model=model,
            api_key=apikey,
            base_url=baseurl,
            temperature=0
        )

        response = llm.invoke("Hello Buddy")
        logger.info("LLM connection successfull")
        return llm

    except Exception as exc:
        logger.error("LLM connection failed: %s", exc)
        return None



def rag_pipeline():
    """Test the full RAG pipeline: load → split → embed → retrieve → generate."""
    try:
        from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS

        # --------------------------------------------
        logger.info("Phase 1 : Loding Documents")
        if not data_dir.exists():
            logger.warning("Data Directory not found")
            logger.info("Skipping RAG test...")
            return 

        loader = DirectoryLoader(
            path=(data_dir),
            glob="*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=False
        )

        docs = loader.load()
        logger.info(f"Loaded {len(docs)} Documnets")

        if not docs:
            logger.warning("No PDF's Found")
            return
        # --------------------------------------------
        logger.info("Phase 2: Splitting text")

        chunk_size = int((os.getenv("CHUNK_SIZE","1000")))
        chunk_overlap = int(os.getenv("CHUNK_OVERLAP","100"))

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        chunks = splitter.split_documents(docs)
        logger.info(f"Split into {len(chunks)} chunks")

        # --------------------------------------------
        logger.info("Phase 3 : Embedding & Vector Store Creation")

        emb_model = os.getenv("EMBEDDING_MODEL")
        embedding = HuggingFaceEmbeddings(
            model_name=emb_model,
            model_kwargs={'device':'cpu'}
        )

        vector_store = FAISS.from_documents(chunks, embedding)
        vector_store.save_local(str(vector_dir))
        logger.info(f"Vector store saved to {vector_dir}")

        # Reload and testing
        vector_store = FAISS.load_local(str(vector_dir), embedding, allow_dangerous_deserialization=True)
        logger.info("Vector store reloaded successfully")

        # --------------------------------------------
        logger.info("Phase 4: Testing retrieval + generation")
        from langchain_core.prompts import PromptTemplate

        llm = ChatOpenAI(
                    model=model,
                    api_key=apikey,
                    base_url=baseurl,
                    temperature=0
                )

        prompt = PromptTemplate(
            template="""
            Answer only from the context below.
            If the answer is not in the context, say "I don't know".
            {context}

            Question : {question}
            """,
            input_variables=['context','question']
        )

        rag_chain = prompt | llm

        # testing
        question = "q1 : For a loss event on October 10, 2026, what is the reporting deadline, what must the report include, and what exception may apply?" \
        "q2 : As of November 15, 2026, when are annual fees due, and what are the late fees for Small, Medium, and Large members?" \
        "q3 : What is this standard for, and what model or simulation quality concepts does it define?" \
        "q4 : Which gas-mixture reference materials does this document certify, and what certified values and uncertainties does it report? Cite the relevant pages or tables."
        
        results = vector_store.similarity_search(question, k=4)

        if not results:
            logger.warning("No Results Found for the question")
            return

        # context = "\n\n".join(doc.page_content for doc in results)
        context = "\n\n".join(
            f"Source: {Path(doc.metadata.get('source', 'unknown')).name}\n"
            f"Page: {doc.metadata.get('page', 'unknown')}\n"
            f"{doc.page_content}"
            for doc in results
        )
        responce = rag_chain.invoke({'context':context,'question':question})

        print("\n" + "=" * 50)
        logger.info(f"Query : {question}")
        logger.info(f"Answer : {responce.content}")
        logger.info(f"Sources : {len(results)} chunks retrieved")
        print("\n" + "=" * 50)


    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.info("  Install required packages: pip install langchain langchain-community langchain-openai langchain-huggingface")
    except Exception as exc:
        logger.error("RAG pipeline failed: %s", exc)
        return None

    
def main():

    print("RAG PIPELINE TESTER")

    print("Testing LLM Connections...")
    llm = llm_connections()
    print()

    print("Testing RAG Pipeline...")
    rag_pipeline()
    print()


    print("All Tests Completed.")

if __name__ == "__main__":
    main()