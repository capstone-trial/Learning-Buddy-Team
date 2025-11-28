from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

from app.services import onboarding
from app.services import rag

router = APIRouter()

# --- Pydantic Models for Request/Response ---

class OnboardingQuestion(BaseModel):
    tech_category: str
    difficulty: str
    question_desc: str
    option_1: str
    option_2: str
    option_3: str
    option_4: str

class OnboardingResponse(BaseModel):
    job_role: str
    answers: Dict[str, str]

class ChatMessage(BaseModel):
    role: str = Field(..., description="Role pengirim pesan: 'user' atau 'bot'")
    text: str

class ChatRequest(BaseModel):
    user_id: str = Field(..., description="ID unik pengguna (untuk simulasi progres)")
    query: str = Field(..., description="Pertanyaan baru dari pengguna")
    skill_profile: Dict[str, Any] = Field(..., description="Skill profile terbaru pengguna dari hasil assessment/database")
    chat_history: List[ChatMessage] = Field(default_factory=list, description="Riwayat percakapan sesi saat ini (dikelola oleh Full-Stack)")

class ChatResponse(BaseModel):
    answer: str

# --- Endpoints ---

@router.get("/onboarding/roles", response_model=List[str], summary="Daftar Job Role Tersedia")
def get_available_roles():
    """Endpoint 1: Mendapatkan daftar Job Role/Learning Path yang tersedia."""
    return onboarding.get_initial_job_roles()

@router.get("/onboarding/assessment/{job_role}", response_model=List[OnboardingQuestion], summary="Ambil Pertanyaan Assessment")
def get_onboarding_assessment(job_role: str):
    """Endpoint 2: Mengambil pertanyaan assessment berdasarkan Job Role."""
    questions = onboarding.get_assessment_questions(job_role)
    if not questions:
        raise HTTPException(status_code=404, detail=f"Pertanyaan untuk role '{job_role}' tidak ditemukan.")
    return questions

@router.post("/onboarding/evaluate", response_model=Dict[str, Any], summary="Evaluasi Assessment & Generate Roadmap")
def post_onboarding_evaluation(response: OnboardingResponse):
    """
    Endpoint 3: Mengevaluasi jawaban dan menghasilkan Skill Profile + Initial Roadmap.
    Output: {skill_profile: {}, initial_roadmap: []}
    """
    skill_profile = onboarding.evaluate_assessment(response.job_role, response.answers)
    initial_roadmap = onboarding.generate_initial_roadmap(skill_profile)
    
    # Di dunia nyata, di sini Anda akan menyimpan skill_profile ke database
    
    return {
        "skill_profile": skill_profile,
        "initial_roadmap": initial_roadmap
    }

@router.post("/chat/ask", response_model=ChatResponse, summary="Tanya Learning Buddy (RAG Chatbot)")
def ask_learning_buddy_endpoint(request: ChatRequest):
    """
    Endpoint 4: Core Logic Chatbot (RAG + Gemini 2.5).
    Menerima riwayat chat dari Front-End untuk menjaga konteks percakapan.
    """
    if not request.skill_profile:
        raise HTTPException(status_code=400, detail="Skill profile harus disediakan untuk personalisasi.")
        
    # Konversi ChatMessage Pydantic Model ke Dict standar untuk fungsi RAG
    history_dict_list = [{"role": msg.role, "text": msg.text} for msg in request.chat_history]
        
    answer = rag.ask_learning_buddy(
        request.user_id, 
        request.query, 
        request.skill_profile, 
        history_dict_list # Mengirim history ke RAG
    )
    return ChatResponse(answer=answer)