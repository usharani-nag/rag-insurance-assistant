"""
RAG pipeline over a PDF: load -> split -> embed -> store -> retrieve -> answer.
Install:
pip install langchain-community langchain-text-splitters langchain-huggingface \
langchain-chroma langchain-openai pypdf sentence-transformers
Set your key (Windows PowerShell):
$env:OPENAI_API_KEY="your-key"
"""

import io
import shutil
from contextlib import redirect_stdout
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------------------------------------------- CONFIG
PROJECT_FOLDER = Path(__file__).resolve().parent
PDF_FOLDER = PROJECT_FOLDER / "documents"
CHROMA_DIR = str(PROJECT_FOLDER / "chroma_db")
COLLECTION_NAME = "motor_insurance"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 100 # drops tiny chunks such as the cover title
USE_OPENAI_EMBEDDINGS = False
LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"
REBUILD_DB = False # True = wipe and re-ingest; False = reuse existing DB
VERBOSE = False # True = print debug output for every stage
MODE = "chat" # "chat" = ask your own questions, "eval" = run EVAL_SET
# Fill in ~10 questions. "keywords" must ALL appear in a correct answer.
# "page" is where the answer lives in the PDF (None = should not be found).
EVAL_SET = [
    {"q": "Is windscreen damage covered?",
    "keywords": ["windscreen"], "page": 19},
    {"q": "What is the claims phone number?",
    "keywords": ["0345 030 8647"], "page": 1},
    {"q": "What is the capital of France?",
    "keywords": ["not found"], "page": None},
    # add more from the PDF, same format
    ]
PROMPT_TEMPLATE = """You are a helpful assistant answering questions about an insurance policy.
Answer using ONLY the context below.
If the answer is not in the context, reply exactly: "Not found in the policy documents."
Only say something is not covered if the context explicitly says so.
Only use a "covered"/"Not covered" split when the question is about what the policy covers.
For other questions, answer directly in plain sentences. Cite page numbers like (p. 2).
Answer in 1 to 3 sentences. Include any conditions, limits or excesses mentioned, and cite 
the page for each claim, like (p. 19).
Context:
{context}

Question: {question}"""

def log(*args):
    if VERBOSE:
        print(*args)

# ------------------------------------------------- STAGE 1: LOAD THE PDF
def load_pdf():
    pdf_files = sorted(PDF_FOLDER.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF found in {PDF_FOLDER}")
    pdf_path = pdf_files[0]
    documents = PyPDFLoader(str(pdf_path)).load()
    print("PDF loaded:", pdf_path.name, "| pages:", len(documents))
    log("\nFirst page content:")
    log(documents[0].page_content[:500])
    return documents

# ---------------------------------------------- STAGE 2: SPLIT INTO CHUNKS
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    # Remove tiny, low-information chunks (cover titles, page numbers, etc.)
    chunks = [c for c in chunks if len(c.page_content.strip()) >=
    MIN_CHUNK_CHARS]
    print("Total chunks:", len(chunks))
    for i, chunk in enumerate(chunks[:3]):
        log(f"\n--- CHUNK {i + 1} ---")
        log("Page number:", chunk.metadata.get("page", 0) + 1)
        log("Text:", chunk.page_content[:300])
    return chunks

# ------------------------------------------------ STAGE 3: EMBEDDING MODEL
def load_embedding_model():
    if USE_OPENAI_EMBEDDINGS:
        embedding_model = OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)
    else:
        embedding_model = HuggingFaceEmbeddings(model_name=LOCAL_EMBEDDING_MODEL)
    print("Embedding model loaded.")
    return embedding_model

# ------------------------------------------- STAGE 4: STORE IN THE VECTOR DB
def build_vectorstore(chunks, embedding_model):
    if REBUILD_DB:
        shutil.rmtree(CHROMA_DIR, ignore_errors=True) # prevents duplicates

    vectorstore = None
    if Path(CHROMA_DIR).exists():
        vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embedding_model,
            persist_directory=CHROMA_DIR,
        )
        if len(vectorstore.get()["ids"]) == 0: # empty collection: rebuild
            vectorstore = None
        else:
            print("Loaded existing ChromaDB.")

    if vectorstore is None:
        # Stable IDs: re-running overwrites instead of duplicating
        ids = [
            f"{Path(c.metadata.get('source', 'doc')).name}"
            f"-p{c.metadata.get('page', 0)}-{i}"
            for i, c in enumerate(chunks)
        ]
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DIR,
            ids=ids,
        )
        print("Stored chunks in ChromaDB.")
    print("Total stored chunks:", len(vectorstore.get()["ids"]))
    return vectorstore

# ------------------------------------------------------ STAGE 5: RETRIEVAL
def retrieve(vectorstore, question):
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 6, "fetch_k": 20, "lambda_mult": 0.5},
    )
    retrieved_docs = retriever.invoke(question)
    log("\nNumber of retrieved chunks:", len(retrieved_docs))
    for i, doc in enumerate(retrieved_docs):
        log(f"\n--- Retrieved Chunk {i + 1} ---")
        log("Page:", doc.metadata.get("page", 0) + 1)
        log("Content:")
        log(doc.page_content[:500])
    return retrieved_docs

# ---------------------------------------------------- STAGE 6: GENERATION
_llm = None

def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model=LLM_MODEL, temperature=0) # needs OPENAI_API_KEY
    return _llm

def generate_answer(question, retrieved_docs):
    context = "\n\n".join(
        f"[Page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
        for d in retrieved_docs
    )
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    return get_llm().invoke(prompt).content

# -------------------------------------------------------- MODE 1: CHAT
def chat(vectorstore):
    print("\nAsk about the policy (type 'quit' to exit)")
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        docs = retrieve(vectorstore, question)
        answer = generate_answer(question, docs)
        pages = sorted({d.metadata.get("page", 0) + 1 for d in docs})
        print("\n================ ANSWER ================")
        print(answer)
        print("\nPages retrieved:", pages)

# -------------------------------------------------------- MODE 2: EVAL
def run_eval(vectorstore):
    passed = hits = 0
    for item in EVAL_SET:
        with redirect_stdout(io.StringIO()): # silence debug prints
            docs = retrieve(vectorstore, item["q"])
            answer = generate_answer(item["q"], docs)
        pages = {d.metadata.get("page", 0) + 1 for d in docs}
        correct = all(k.lower() in answer.lower() for k in item["keywords"])
        hit = item["page"] is None or item["page"] in pages

        passed += correct
        hits += hit
        print(f"\nQ: {item['q']}")
        print(
            f" answer correct: {'PASS' if correct else 'FAIL'}"
            f" | right page retrieved: {'YES' if hit else 'NO'}"
        )
        if not correct:
            print(" ANSWER:", answer[:300])
    n = len(EVAL_SET)
    print(f"\n=== Answer accuracy: {passed}/{n} | Retrieval hit rate: {hits}/{n} ===")

# ------------------------------------------------------------------ MAIN
def main():
    documents = load_pdf() # Stage 1
    chunks = split_documents(documents) # Stage 2
    embedding_model = load_embedding_model() # Stage 3
    vectorstore = build_vectorstore(chunks, embedding_model) # Stage 4
    if MODE == "eval":
        run_eval(vectorstore) # Stages 5 + 6 over the eval set
    else:
        chat(vectorstore) # Stages 5 + 6 interactively

if __name__ == "__main__":
    main()