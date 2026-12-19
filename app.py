import os
import uuid

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
DB_FOLDER = "chroma_RAG_db"

COLLECTION_NAME = "ragspace_document"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DB_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# Models

# embedding_model = GoogleGenerativeAIEmbeddings(
#     model="gemini-embedding-001"
# )
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = init_chat_model("groq:openai/gpt-oss-120b")

# Application state
uploaded_file_path = None
uploaded_filename = None

retriever = None
db_ready = False

chat_history = []

# Prompt template
promptTemplate = ChatPromptTemplate.from_messages([
    ("system", """
    You are a helpful AI Assistant.

    Use ONLY the provided context to answer the question.

    If the answer is not present in the context,
    say: "I could not find the answer in the document."
    """),

    ("human", """
    Context:
    {context}

    Previous conversation:
    {history}

    Question:
    {question}
    """)
])


# Function to delete the previous vector collection
def delete_previous_collection():

    try:

        vectorStore = Chroma(
            persist_directory=DB_FOLDER,
            collection_name=COLLECTION_NAME,
            embedding_function=embedding_model
        )

        vectorStore.delete_collection()

    except Exception as e:

        print("Collection cleanup:", e)


# Function to remove previously uploaded PDFs
def delete_previous_files():

    for filename in os.listdir(UPLOAD_FOLDER):

        file_path = os.path.join(UPLOAD_FOLDER, filename)

        if os.path.isfile(file_path):
            os.remove(file_path)


@app.route("/", methods=["GET", "POST"])
def home():

    global uploaded_file_path
    global uploaded_filename
    global retriever
    global db_ready
    global chat_history

    error = None
    upload_success = False


    # Reset application state when the page is opened or refreshed
    if request.method == "GET":

        uploaded_file_path = None
        uploaded_filename = None

        retriever = None
        db_ready = False

        chat_history = []

    if request.method == "POST":

        action = request.form.get("action")


        # STEP 1: Upload PDF
        if action == "upload":

            file = request.files.get("pdf_file")

            if not file or file.filename == "":

                error = "Please select a PDF file."

            elif not file.filename.lower().endswith(".pdf"):

                error = "Only PDF files are allowed."
            else:

                try:
                    filename = secure_filename(file.filename)

                    if not filename:
                        raise ValueError("Invalid PDF filename.")

                    # Reset previous document state
                    uploaded_file_path = None
                    uploaded_filename = None

                    retriever = None
                    db_ready = False

                    chat_history = []

                    # Remove previous uploaded PDF
                    delete_previous_files()

                    # Remove previous vector database collection
                    delete_previous_collection()

                    # Save new PDF
                    unique_name = (
                        uuid.uuid4().hex[:8] + "_" + filename
                    )

                    uploaded_file_path = os.path.join(
                        UPLOAD_FOLDER,
                        unique_name
                    )

                    file.save(uploaded_file_path)

                    uploaded_filename = filename

                    upload_success = True

                except Exception as e:
                    error = f"Upload failed: {str(e)}"


        # STEP 2: Create Vector Database
        elif action == "create_db":

            if not uploaded_file_path or not os.path.exists(uploaded_file_path):
                error = "Please upload a PDF first."

            else:
                try:
                    # Load PDF
                    loader = PyPDFLoader(uploaded_file_path)
                    documents = loader.load()

                    # Split documents into chunks
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=500,
                        chunk_overlap=200
                    )
                    chunks = splitter.split_documents(documents)

                    if not chunks:
                        raise ValueError(
                            "No readable text found in the PDF."
                        )

                    # Remove previous collection before creating a new one
                    delete_previous_collection()

                    # Create vector database
                    vectorStore = Chroma.from_documents(
                        documents=chunks,
                        embedding=embedding_model,
                        persist_directory=DB_FOLDER,
                        collection_name=COLLECTION_NAME
                    )

                    # Create retriever
                    retriever = vectorStore.as_retriever(
                        search_type="mmr",
                        search_kwargs={
                            "k": 4,
                            "fetch_k": 10,
                            "lambda_mult": 0.5
                        }
                    )

                    db_ready = True
                except Exception as e:
                    retriever = None
                    db_ready = False

                    error = f"Processing failed: {str(e)}"

        # STEP 3: Ask Questions
        elif action == "ask":
            question = request.form.get("question", "").strip()

            if not db_ready or retriever is None:
                error = "Please create the vector database first."

            elif not question:
                error = "Please enter a question."

            else:
                try:
                    # Retrieve relevant documents
                    docs = retriever.invoke(question)

                    context = "\n\n".join(
                        [doc.page_content for doc in docs]
                    )

                    # Prepare conversation history
                    history = "\n".join(
                        [
                            f"{message['role']}: {message['content']}"
                            for message in chat_history
                        ]
                    )

                    # Prepare prompt
                    final_prompt = promptTemplate.invoke({
                        "context": context,
                        "history": history,
                        "question": question
                    })

                    # Generate AI response
                    response = llm.invoke(final_prompt)
                    answer = response.content

                    # Store conversation
                    chat_history.append({
                        "role": "You",
                        "content": question
                    })

                    chat_history.append({
                        "role": "AI",
                        "content": answer
                    })

                except Exception as e:
                    error = f"Error generating answer: {str(e)}"


    return render_template(
        "index.html",
        uploaded_filename=uploaded_filename,
        db_ready=db_ready,
        chat_history=chat_history,
        error=error,
        upload_success=upload_success
    )

if __name__ == "__main__":
    app.run(debug=True)
