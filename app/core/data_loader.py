import pandas as pd
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, List, Any, Optional

# Konstanta untuk path data (asumsi file CSV berada di folder 'data/' relatif terhadap root proyek)
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data")

class KnowledgeBase:
    """
    Mengelola semua data yang dimuat dari CSV.
    - course_texts dan vectorizer/course_vectors mensimulasikan Vector Database (VDB) untuk RAG.
    - user_progress_data bertindak sebagai Database Progres Pengguna.
    """
    def __init__(self):
        self.course_data: pd.DataFrame = pd.DataFrame()
        self.tech_questions: pd.DataFrame = pd.DataFrame()
        self.skill_keywords: pd.DataFrame = pd.DataFrame()
        self.user_progress_data: pd.DataFrame = pd.DataFrame() # Data Progres Pengguna

        # Simulasi Vector Store / Knowledge Base untuk RAG
        self.vectorizer: TfidfVectorizer = None
        self.course_vectors: np.ndarray = None
        self.course_texts: List[str] = []

    def load_all_data(self):
        """Memuat semua data CSV dari folder data/."""
        print("Mulai memuat data...")
        try:
            # Data Mapping Utama
            lp_data = pd.read_csv(os.path.join(DATA_PATH, "LP and Course Mapping - Learning Path.csv"))
            course_metadata = pd.read_csv(os.path.join(DATA_PATH, "Resource Data Learning Buddy - Learning Path Answer.csv"))
            course_details = pd.read_csv(os.path.join(DATA_PATH, "LP and Course Mapping - LP + Course.csv"))

            # Data Assessment & Keywords
            self.tech_questions = pd.read_csv(os.path.join(DATA_PATH, "Resource Data Learning Buddy - Current Tech Questions.csv"))
            self.skill_keywords = pd.read_csv(os.path.join(DATA_PATH, "Resource Data Learning Buddy - Skill Keywords.csv"))
            
            # Data Progres Pengguna (Simulasi Database)
            self.user_progress_data = pd.read_csv(os.path.join(DATA_PATH, "Resource Data Learning Buddy - Student Progress.csv"))
            
            # Gabungkan Course Details dan Metadata
            self.course_data = pd.merge(course_details, 
                                        course_metadata[['name', 'summary', 'description', 'course_difficulty', 'technologies']],
                                        left_on='course_name', right_on='name', how='left').drop(columns=['name'])

            self._create_rag_chunks()
            self._create_embeddings_simulation()
            print(f"Pemuatan data, VDB (simulasi), dan {len(self.user_progress_data)} data progres selesai.")

        except FileNotFoundError as e:
            print(f"ERROR: File tidak ditemukan: {e}. Pastikan semua file CSV ada di folder 'data/'")
            raise e
        except Exception as e:
            print(f"ERROR saat memuat data: {e}")
            raise e

    def _create_rag_chunks(self):
        """Membuat potongan teks (chunks) yang diperkaya untuk RAG."""
        chunks = []
        course_groups = self.course_data.groupby('course_name').agg({
            'learning_path_name': 'first',
            'course_level_str': 'first',
            'tutorial_title': lambda x: ', '.join(set(x)), 
            'summary': 'first',
            'description': 'first'
        }).reset_index()

        for index, row in course_groups.iterrows():
            chunk = (
                f"Course: {row['course_name']} | Level: {row['course_level_str']} | "
                f"Learning Path: {row['learning_path_name']}. "
                f"Summary: {row['summary']}. "
                f"Detail Description: {row['description']}. "
                f"Materi Utama: {row['tutorial_title']}."
            )
            chunks.append(chunk)
            
        self.course_texts = chunks

    def _create_embeddings_simulation(self):
        """Simulasi pembuatan vektor (VDB) menggunakan TF-IDF."""
        if self.course_texts:
            self.vectorizer = TfidfVectorizer(stop_words=None)
            self.course_vectors = self.vectorizer.fit_transform(self.course_texts)
        else:
            self.course_vectors = np.array([])
            
    def get_user_progress_for_rag(self, user_id: str) -> List[Dict[str, Any]]:
        """
        Mengambil data progres pengguna dan memformatnya untuk konteks RAG.
        
        PERBAIKAN: Menggunakan kolom 'email' yang unik sebagai ID filter, 
        mengatasi masalah nama ganda.
        """
        
        # Definisikan kolom unik yang akan digunakan untuk filter
        FILTER_COLUMN = 'email' 

        # Mapping user_id yang dikirim API ke ID UNIK (email) untuk simulasi
        # *Catatan: Email ini diverifikasi dari data 'Resource Data Learning Buddy - Student Progress.csv'*
        if user_id == "sample_user_1":
            unique_identifier = 'sari.kusuma6@example.com' 
        elif user_id == "sample_user_2":
            unique_identifier = 'hana.pratama3@example.com'
        else:
            # Fallback ke email pengguna pertama di dataset
            unique_identifier = self.user_progress_data[FILTER_COLUMN].iloc[0] if not self.user_progress_data.empty else None

        if not unique_identifier:
            return []

        # Filter data berdasarkan ID UNIK (email)
        user_data = self.user_progress_data[
            self.user_progress_data[FILTER_COLUMN] == unique_identifier
        ].to_dict('records')
        
        progress_details = [{
            "course_name": item['course_name'],
            "completed_tutorials": item['completed_tutorials'],
            "active_tutorials": item['active_tutorials'],
            "is_graduated": item['is_graduated']
        } for item in user_data if 'course_name' in item]

        return progress_details


# Instansiasi KnowledgeBase sebagai Singleton
knowledge_base = KnowledgeBase()
knowledge_base.load_all_data()