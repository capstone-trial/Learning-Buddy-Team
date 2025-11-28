import pandas as pd
import os
from typing import List, Dict, Tuple, Any
from app.core.data_loader import knowledge_base

# Ambil data dari KnowledgeBase
tech_questions_df = knowledge_base.tech_questions
lp_data_df = knowledge_base.course_data.drop_duplicates(subset=['learning_path_name'])

# Path ke file Interest Questions (diperlukan untuk memuat ulang data spesifik)
INTEREST_QUESTIONS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
    "data", 
    "Resource Data Learning Buddy - Current Interest Questions.csv"
)
interest_questions_df = pd.read_csv(INTEREST_QUESTIONS_PATH)


# Mapping LP ke Job Role (misal: "AI Engineer")
JOB_ROLE_TO_LP = {row['learning_path_name']: row['learning_path_name'] for index, row in lp_data_df.iterrows()}

# --- Fungsi untuk Pengguna Anonim/Baru (Berdasarkan Minat) ---

def get_interest_assessment() -> List[Dict[str, Any]]:
    """
    Mengambil pertanyaan minat kualitatif dari Current Interest Questions.csv.
    """
    questions = []
    
    # Ambil daftar unik pertanyaan (question_desc)
    unique_questions = interest_questions_df['question_desc'].unique()
    
    for q_desc in unique_questions:
        options_data = interest_questions_df[interest_questions_df['question_desc'] == q_desc]
        
        # Buat dictionary options {option_text: category}
        options = {
            row['option_text']: row['category']
            for index, row in options_data.iterrows()
        }
        
        questions.append({
            "question_desc": q_desc,
            "options": options
        })
        
    return questions

def evaluate_interest(answers: Dict[str, str]) -> Dict[str, str]:
    """
    Mengevaluasi jawaban minat pengguna dan mengembalikan Job Role yang paling mungkin.
    """
    
    category_counts = {}
    
    # Map kembali option_text ke category (Job Role) menggunakan data penuh
    for q_desc, selected_text in answers.items():
        # Cari baris di CSV yang cocok dengan pertanyaan DAN opsi yang dipilih
        match = interest_questions_df[
            (interest_questions_df['question_desc'] == q_desc) &
            (interest_questions_df['option_text'] == selected_text)
        ]
        
        if not match.empty:
            # Ambil kategori yang sesuai
            category = match['category'].iloc[0]
            category_counts[category] = category_counts.get(category, 0) + 1
            
    # 1. Tentukan kategori teratas
    if not category_counts:
        return {"suggested_role": "Software Developer Umum", "reason": "Tidak ada kategori minat yang terdeteksi. Disarankan memulai dengan dasar pemrograman."}
    
    # Job Role dengan skor tertinggi
    top_category = max(category_counts, key=category_counts.get)
    
    # 2. Mapping Kategori ke Learning Path Dicoding yang Tepat
    role_map = {
        'Android Development': 'Android Developer',
        'Artificial Intelligence': 'AI Engineer',
        'Cloud Computing': 'Google Cloud Professional',
        'Web Development': 'Front-End Web Developer', 
        'Mobile Development': 'Multi-Platform App Developer' 
    }
    
    # Jika kategori minat cocok dengan key di role_map, gunakan Learning Path Name yang sesuai
    suggested_role = role_map.get(top_category, "Software Developer Umum")
    
    return {"suggested_role": suggested_role, "reason": f"Pola minat Anda sangat kuat di area {top_category}."}

# --- Fungsi Onboarding Eksisting (Perlu Dipertahankan) ---

def get_initial_job_roles() -> List[str]:
    """Mendapatkan daftar Job Role (Learning Path) yang tersedia."""
    return list(JOB_ROLE_TO_LP.keys())

def get_assessment_questions(job_role: str) -> List[Dict[str, str]]:
    """
    Mengambil pertanyaan assessment teknologi yang relevan berdasarkan Job Role yang dipilih.
    """
    category_map = {
        'Android Developer': 'Android',
        'Data Scientist': 'Data',
        'Back-End Developer JavaScript': 'Web',
        'Front-End Web Developer': 'Web',
        'iOS Developer': 'iOS',
        'MLOps Engineer': 'Machine Learning',
        'AI Engineer': 'Machine Learning',
        'DevOps Engineer': 'Cloud Computing',
        'Google Cloud Professional': 'Cloud Computing',
        'Multi-Platform App Developer': 'Multi Platform',
        'React Developer': 'Web',
    }
    
    category = category_map.get(job_role, "")
    
    if not category:
        return []

    questions = tech_questions_df[
        tech_questions_df['tech_category'].str.contains(category, case=False, na=False)
    ].copy()

    return questions[[
        'tech_category', 
        'difficulty', 
        'question_desc', 
        'option_1', 
        'option_2', 
        'option_3', 
        'option_4'
    ]].to_dict('records')

def evaluate_assessment(job_role: str, answers: Dict[str, str]) -> Dict[str, Any]:
    """
    Mengevaluasi jawaban pengguna dan menghasilkan Skill Profile yang dipersonalisasi.
    """
    category_map = {
        'Android Developer': 'Android',
        'Data Scientist': 'Data',
        'Back-End Developer JavaScript': 'Web',
        'Front-End Web Developer': 'Web',
        'iOS Developer': 'iOS',
        'MLOps Engineer': 'Machine Learning',
        'AI Engineer': 'Machine Learning',
        'DevOps Engineer': 'Cloud Computing',
        'Google Cloud Professional': 'Cloud Computing',
        'Multi-Platform App Developer': 'Multi Platform',
        'React Developer': 'Web',
    }
    category = category_map.get(job_role, "")

    questions = tech_questions_df[
        tech_questions_df['tech_category'].str.contains(category, case=False, na=False)
    ]
    
    skill_profile = {"job_role": job_role, "skills": {}}
    
    scores = {"beginner": 0, "intermediate": 0, "advanced": 0}
    max_scores = {"beginner": 0, "intermediate": 0, "advanced": 0}

    for q_index, row in questions.iterrows():
        q_text = row['question_desc']
        difficulty = row['difficulty']
        correct_answer = row['correct_answer']
        max_scores[difficulty] += 1
        
        if q_text in answers and answers[q_text] == correct_answer:
            scores[difficulty] += 1
    
    for level in ["beginner", "intermediate", "advanced"]:
        if max_scores[level] > 0:
            percentage = (scores[level] / max_scores[level]) * 100
            
            if percentage >= 80:
                skill_level = "Advanced"
            elif percentage >= 40:
                skill_level = "Intermediate"
            else:
                skill_level = "Beginner"
        else:
             skill_level = "Not Assessed"

        skill_profile["skills"][f"{category} ({level})"] = {
            "score": scores[level], 
            "total": max_scores[level], 
            "level": skill_level,
            "percentage": round(percentage, 2) if max_scores[level] > 0 else 0
        }
    
    return skill_profile

def generate_initial_roadmap(skill_profile: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Menghasilkan rekomendasi roadmap awal berdasarkan Skill Profile.
    """
    role_name = skill_profile['job_role']
    
    # Filter kursus berdasarkan Job Role/Learning Path
    relevant_courses = knowledge_base.course_data[
        knowledge_base.course_data['learning_path_name'] == role_name
    ]
    
    # Urutkan berdasarkan level: Dasar (1) -> Pemula (2) -> Menengah (3) -> Mahir (4)
    level_order = {"Dasar": 1, "Pemula": 2, "Menengah": 3, "Mahir": 4, "Profesional": 5}
    relevant_courses['level_sort'] = relevant_courses['course_level_str'].map(level_order)
    
    # Hapus duplikat nama kursus
    recommended_courses = relevant_courses.sort_values(by='level_sort').drop_duplicates(subset=['course_name'])
    
    # Format output
    roadmap = []
    # Ambil 6 kursus yang paling dasar (level_sort terendah)
    for index, row in recommended_courses.head(6).iterrows():
        
        # --- PERBAIKAN KRITIS: Penanganan data NaN/float sebelum diolah ---
        description_str = str(row['description']) if pd.notna(row['description']) else ""
        
        desc_summary = ""
        if description_str:
             # Memotong deskripsi hingga 'Target dan Sasaran Siswa'
            desc_summary = description_str.split('Target dan Sasaran Siswa')[0].replace('\n', ' ').strip()
        
        roadmap.append({
            "course_name": row['course_name'],
            "level": row['course_level_str'],
            "summary": str(row['summary']) if pd.notna(row['summary']) else "Deskripsi singkat tidak tersedia.",
            "long_description_snippet": desc_summary
        })
    
    return roadmap