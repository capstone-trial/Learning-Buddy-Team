from fastapi import FastAPI
from app.api import endpoints
from app.core.data_loader import knowledge_base
import os

app = FastAPI(
    title="Learning Buddy ML Service API - A25-CS181 Team Solid Selalu",
    description="API untuk Personalized Onboarding, Skill Assessment, dan RAG Chatbot.",
    version="1.0.0"
)

# Sertakan router endpoint
app.include_router(endpoints.router, prefix="/api/v1")

@app.on_event("startup")
async def startup_event():
    """Memuat data saat startup aplikasi."""
    print("Memulai aplikasi...")
    # Data sudah dimuat saat KnowledgeBase diinstansiasi di data_loader.py

@app.get("/", include_in_schema=False)
def root():
    """Endpoint root sederhana."""
    return {"message": "Learning Buddy ML Service is running. Access /docs for API documentation."}

# jalankan ini dengan uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
