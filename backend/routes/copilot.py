
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import traceback

from src.ai_copilot.gemini_copilot import ask_with_fallback

router = APIRouter(tags=["AI Copilot"])


class CopilotRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    run_id: Optional[str] = None


@router.post("/ai-assistant/chat")
def chat_with_copilot(request: CopilotRequest):
    try:
        result = ask_with_fallback(
            request.question,
            run_id=request.run_id
        )
        return result

    except FileNotFoundError as error:
        print("COPILOT FILE ERROR:", str(error))
        raise HTTPException(
            status_code=404,
            detail="Monitoring run or report not found."
        )

    except Exception as error:
        print("\n========== AI COPILOT ERROR ==========")
        traceback.print_exc()
        print("=======================================\n")

        raise HTTPException(
            status_code=500,
            detail=f"AI Copilot failed: {str(error)}"
        )
