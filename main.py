from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# from vectorStore we have to only retrieve from chroma_db, not have to store anything thats why use only location and model, and don't add from_documents as well
vectorStore = Chroma(
    persist_directory = "chroma_RAG_db",
    embedding_function = embedding_model
)

# We are retrieving the result from existing document vector store
retriever = vectorStore.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k" : 4,                 # then, from 10 it selects top 4 documents
        "fetch_k" : 10,           # This means, firsh it selects 10 documents
        "lambda_mult" : 0.5      # In lambda_mult, we have 0-1 value. ) means more diverse result and 1 means less diverse results
    }
)

llm = init_chat_model("groq:openai/gpt-oss-120b")

# In context we are providing above retriever context
# Create prompt template
promptTemplate = ChatPromptTemplate.from_messages([
    ("system", """
You are a helpful AI Assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context, 
say: "I could not find the answer in the document."

"""),

    ("human", """
Context : {context}

Question : {question}
""")
])

print("\n ****************** RAG SYSTEM CHATBOT ****************** \n")
print("Type 0 to exit.\n")

while True:
    query = input("\nYou: ")
    if query == "0":
        break

    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # invoke prompt
    final_prompt = promptTemplate.invoke(
        {
            "context" : context,
            "question" : query
        }
    )

    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.text}")