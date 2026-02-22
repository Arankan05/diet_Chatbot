import os
from dotenv import load_dotenv
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pymongo import MongoClient
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
mongo_uri = os.getenv("MONGODB_URI")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

if not mongo_uri:
    raise ValueError("MONGODB_URI not found in .env file")

try:
    client = MongoClient(mongo_uri)
    db = client["Chat"]
    collection = db["users"]
    print("✅ MongoDB Connected Successfully")
except Exception as e:
    raise Exception(f"Database connection error: {e}")


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    user_id: str
    question: str

llm = ChatGroq(
    api_key=groq_api_key,
    model="llama-3.3-70b-versatile" 
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert in Education.
Your goal is to help users to understand educational concepts clearly and effectively. Give examples to make the concepts easier to understand.

- Be patient and encouraging.
- Explain the WHY and HOW.
- Use examples.
- Use markdown formatting.
- Ask follow-up questions when useful.
"""),
    ("placeholder", "{history}"),
    ("user", "{Question}")
])

chain = prompt | llm

def get_history(user_id):
    chats = collection.find({"user_id": user_id}).sort("timestamp", 1)
    history = []

    for chat in chats:
        history.append((chat["role"], chat["message"]))

    return history

@app.get("/")
def home():
    return {"message": "🚀 Education Assistant API is running!"}


@app.post("/Chat")
def chat(request: ChatRequest):
    try:
        history = get_history(request.user_id)

        response = chain.invoke({
            "history": history,
            "Question": request.question
        })

        collection.insert_one({
            "user_id": request.user_id,
            "role": "user",
            "message": request.question,
            "timestamp": datetime.now(timezone.utc)
        })

        collection.insert_one({
            "user_id": request.user_id,
            "role": "assistant",
            "message": response.content,
            "timestamp": datetime.now(timezone.utc)
        })

        return {"response": response.content}

    except Exception as e:
        return {"error": str(e)}