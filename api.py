# file: api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uuid
from agent_router import process_turn

app = FastAPI()

class ChatRequest(BaseModel):
    user_id: str
    message: str

@app.post("/session")
def create_session():
    sid = str(uuid.uuid4())
    return {"session_id": sid}

@app.post("/chat/{session_id}")
def chat(session_id: str, req: ChatRequest):
    res = process_turn(session_id, req.user_id, req.message)
    return res
