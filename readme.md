
# 🚀 Learning Buddy ML Service

Repository ini berisi layanan Machine Learning berbasis FastAPI untuk kebutuhan RAG, penilaian skill, dan penyusunan roadmap pembelajaran.

---

## 📥 1. Clone Repository

```bash
git clone https://github.com/Learning-Buddy-Team/learning_buddy_ml_service.git
```

## 🧪 2. Buat Virtual Environment
 
### Windows
```bash
python -m venv .env
```
### Aktifkan Virtual Environment
```bash
.env\Scripts\activate

```


## 📦 3. Install Requirements
```bash
pip install -r requirements.txt

```

## 🔐 4. Buat File .envku
Buat file bernama .envku di root project, lalu isi API Key Gemini:
```bash
GEMINI_API_KEY=YOUR_GEMINI_API_KEY

```

## ▶️ 5. Jalankan Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```


# 📘 Documentation Overview

Repositori ini terdiri dari ML Service api:

1. **ML Service (FastAPI/Python)**  
2. ** Penjelasan penggunaan Api untuk Full-Stack Application (Laravel)**

Di bawah ini adalah dokumentasi teknis untuk repositori.

---

# 1. 📡 README — ML Service (FastAPI / Python)

Dokumentasi teknis untuk tim yang mengelola backend AI.

Akses API (local):  
👉 `http://127.0.0.1:8000/docs`

---

## 🔌 API Utama
<img src="docreadme/image.png" alt="Deskripsi Gambar" width="800"/>

Layanan ini menyediakan API untuk dikonsumsi oleh aplikasi Full-Stack (Laravel).

| Endpoint | Metode | Deskripsi | Kebutuhan |
|---------|--------|-----------|-----------|
| `/onboarding/roles` | GET | Mendapatkan daftar Job Role. | - |
| `/onboarding/assessment/{role}` | GET | Mendapatkan semua pertanyaan teknis (B, I, A). | Path: `job_role` |
| `/onboarding/evaluate` | POST | Menghitung skor assessment dan menghasilkan `skill_profile` + `initial_roadmap`. | Body: `job_role`, `answers` |
| `/chat/ask` | POST | Core RAG Chatbot. Mengembalikan jawaban dari model LLM. | Body: `user_id`, `query`, `skill_profile`, `chat_history` |

---

# 2. 🖥️ README — Full-Stack (Laravel)

Dokumentasi untuk tim Front-End & Database.

---

## 🚀 Panduan Penggunaan (User Journey)

### 1. **Otentikasi**
Pengguna dapat mendaftar atau login melalui:
- `/register`
- `/login`

---

### 2. **Pilih Role**
Setelah login, pengguna diarahkan ke:
- `/onboarding/start`

---

### 3. **Assessment Step-by-Step**
Alur pengisian assessment:

1. Pengguna memilih **Job Role**  
2. Sistem menampilkan soal sesuai level:
   - Beginner  
   - Intermediate  
   - Advanced  
3. Jawaban sementara disimpan ke **Session Laravel**  
4. Setelah selesai, Laravel memanggil API ML Service:

