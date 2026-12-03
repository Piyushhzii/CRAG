from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from typing import List

router = APIRouter()


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: List[Message]


@router.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest, req: Request):
    try:
        #Use existing pipeline from app state (IMPORTANT)
        pipeline = req.app.state.rag_pipeline

        #Get latest user message
        user_query = request.messages[-1].content

        #Call pipeline (NO await)
        result = pipeline.query(user_query)

        #Extract answer safely
        answer = result if isinstance(result, str) else result.get("answer", "")

        return {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": answer
                    }
                }
            ]
        }

    except Exception as e:
        # ✅ Proper error handling (important for OpenWebUI)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/v1/models")
async def models():
    return {
        "data": [
            {"id": "crag-model", "object": "model"}
        ]
    }