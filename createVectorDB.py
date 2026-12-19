from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# Step 1: Load Document
data = PyPDFLoader("../Java Notes.pdf")

doc = data.load()

# Step 2: Splitting and creating chunk
splitter = RecursiveCharacterTextSplitter(
    # Your Gemini free-tier project has a limit of 100 embedding requests per minute for this model.
    chunk_size = 500,
    chunk_overlap = 200
)
chunk = splitter.split_documents(doc)


print("Total pages:", len(doc))
print("Total chunks:", len(chunk))

# Step 3: Define embedding models
# embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 4: Create vector stores and store embeddings
vectorStores = Chroma.from_documents(
    documents = chunk,
    embedding = embedding_model,
    persist_directory = "chroma_RAG_db"
)

