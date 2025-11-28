import requests
import os
import numpy as np
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any, Optional
from app.core.data_loader import knowledge_base
from typing import List, Dict, Any, Optional, Tuple

# Ganti ini dengan API Key Anda yang sebenarnya
# Untuk deployment final, gunakan environment variable
# Load file .env
load_dotenv(".envku")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("API Key tidak ditemukan. Pastikan file .env sudah benar.")
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent"

def retrieve_context(query: str, top_k: int = 3) -> List[str]:
    """
    Mencari konteks yang relevan dari VDB Simulasi (TF-IDF).
    """
    if not knowledge_base.course_vectors.size:
        return ["Konteks data Dicoding tidak tersedia."]

    # Vektorisasi query pengguna menggunakan vectorizer yang sudah dilatih
    # Perlu memastikan query_vector memiliki dimensi yang sama dengan course_vectors
    try:
        query_vector = knowledge_base.vectorizer.transform([query])
    except ValueError as e:
        # Jika vectorizer belum dilatih (meskipun seharusnya tidak terjadi setelah load_all_data)
        print(f"Error vectorizing query: {e}")
        return ["Gagal memproses query untuk pencarian konteks."]

    # Hitung Cosine Similarity antara query dan semua dokumen (VDB Search)
    similarity_scores = cosine_similarity(query_vector, knowledge_base.course_vectors).flatten()

    # Dapatkan indeks dokumen dengan skor tertinggi
    top_indices = similarity_scores.argsort()[-top_k:][::-1]

    # Ambil teks konteks
    context = [
        f"Similarity Score: {similarity_scores[i]:.4f} - {knowledge_base.course_texts[i]}" 
        for i in top_indices
    ]
    
    return context

def generate_guidance_prompt(user_id: str, query: str, skill_profile: Dict[str, Any], chat_history: List[Dict[str, str]]) -> Tuple[str, str]:
    """
    Menggabungkan System Prompt, User Context (progress & skill), Chat History, dan Query.
    """
    # 1. Ambil Data Progres (Simulasi dari data loader)
    progress_data_list = knowledge_base.get_user_progress_for_rag(user_id)
    progress_text = "Progress Pengguna:\n"
    if progress_data_list:
        for course in progress_data_list:
            progress_text += (
                f"- Course: {course['course_name']} ({course['completed_tutorials']}/{course['active_tutorials']} tutorials completed). "
                f"Lulus: {'Ya' if course['is_graduated'] else 'Tidak'}."
            )
    else:
        progress_text += "Belum ada riwayat kursus terdaftar."

    # 2. Ambil Data Skill Profile
    skill_text = "\nSkill Profile:\n"
    if skill_profile and skill_profile.get('skills'):
        for skill, detail in skill_profile['skills'].items():
            skill_text += f"- {skill}: Level {detail['level']} ({detail['percentage']}% score).\n"
    else:
        skill_text += "Skill profile belum terisi. Dorong pengguna untuk menyelesaikan onboarding."

    # 3. Kumpulkan Context (RAG VDB Search)
    retrieved_context = retrieve_context(query)
    context_text = "\nInformasi Kursus Dicoding Relevan (Konteks RAG):\n" + "\n---\n".join(retrieved_context)

    # 4. Kumpulkan Riwayat Chat (disediakan Full-Stack)
    history_text = "\nRiwayat Percakapan Sebelumnya:\n"
    for message in chat_history:
        history_text += f"{message['role']}: {message['text']}\n"
    
    if not chat_history:
        history_text += "Belum ada riwayat percakapan dalam sesi ini. Ini adalah percakapan pertama."

    # 5. Final System and User Prompt
    system_instruction = (
        "Anda adalah Learning Buddy AI yang ramah, memotivasi, dan berpengetahuan luas. "
        "Jawab pertanyaan pengguna berdasarkan data yang Anda miliki (Progress Pengguna, Skill Profile, dan Konteks RAG). "
        "Gunakan Bahasa Indonesia formal tetapi suportif. "
        "Jika pertanyaan adalah tentang progres atau kelemahan, analisis data 'Progress Pengguna' dan 'Skill Profile' dan berikan insight spesifik."
        "Jika pertanyaan butuh rekomendasi, gunakan 'Informasi Kursus Dicoding Relevan' untuk menyebutkan nama kursus dan isinya."
        "Jaga konsistensi konteks dengan 'Riwayat Percakapan Sebelumnya'."
    )

    full_query = f"{progress_text}\n{skill_text}\n{context_text}\n{history_text}\n\nPertanyaan Pengguna Saat Ini: {query}"
    
    return system_instruction, full_query

def ask_learning_buddy(user_id: str, query: str, skill_profile: Dict[str, Any], chat_history: List[Dict[str, str]]) -> str:
    """
    Mengirimkan query ke Gemini API setelah diperkaya dengan konteks (RAG).
    """
    system_instruction, user_query = generate_guidance_prompt(user_id, query, skill_profile, chat_history)
    
    # 1. Prepare Payload
    payload = {
        "contents": [{"parts": [{"text": user_query}]}],
        "tools": [{"google_search": {}}], 
        "systemInstruction": {"parts": [{"text": system_instruction}]},
    }

    headers = {'Content-Type': 'application/json'}
    
    # 2. API Call with Simulation/Fallback
    
    try:
        if not API_KEY:
            # Fallback jika API key tidak tersedia
            print("Peringatan: API_KEY tidak disetel. Menggunakan respons simulasi.")
            return (
                "Simulasi Respon (API Key tidak tersedia):\n"
                f"Buddy telah menganalisis: Skill Anda saat ini adalah {skill_profile['job_role']}.\n"
                f"Kelemahan Anda terletak di level {list(skill_profile['skills'].keys())[0]} ({skill_profile['skills'][list(skill_profile['skills'].keys())[0]]['level']}).\n"
                "Saran Buddy: Fokus pada kursus Dasar seperti 'Belajar Dasar Pemrograman JavaScript' (Dasar - Pemula) untuk menguatkan fondasi sebelum melangkah ke level Menengah."
            )
        
        # Real API Call
        response = requests.post(f"{GEMINI_API_URL}?key={API_KEY}", headers=headers, json=payload)
        response.raise_for_status() 
        
        result = response.json()
        
        text = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', 
                "Maaf, Learning Buddy sedang kesulitan memproses jawaban Anda.")
        
        return text

    except requests.exceptions.RequestException as e:
        print(f"Error saat memanggil Gemini API: {e}")
        return "Maaf, terjadi masalah koneksi atau server AI. Silakan coba lagi nanti."
    except Exception as e:
        print(f"Error tidak terduga: {e}")
        return "Maaf, terjadi kesalahan internal saat memproses permintaan Anda."