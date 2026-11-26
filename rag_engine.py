import sqlite3
from typing import List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from db_init import DB_PATH

class ClinicalRAGEngine:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._icd10_rows = None
        self._icd10_vectorizer = None
        self._icd10_matrix = None

    def _fetch_table(self, query: str) -> list:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        conn.close()
        return rows

    def _build_icd10_index(self):
        """首次调用时对 icd10_dict 做一次 TF-IDF 拟合并缓存，避免每次检索都重新拟合上万条目"""
        rows = self._fetch_table("SELECT code, department, standard_name, keywords FROM icd10_dict")
        docs = [f"{r[2]} {r[3].replace(',', ' ')}" for r in rows]
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3))
        matrix = vectorizer.fit_transform(docs) if docs else None
        self._icd10_rows, self._icd10_vectorizer, self._icd10_matrix = rows, vectorizer, matrix

    def retrieve_icd10_candidates(self, dialogue: str, top_k: int = 6) -> str:
        """混合检索最相关的 Top-K 候选 ICD-10 编码"""
        if self._icd10_rows is None:
            self._build_icd10_index()
        rows, vectorizer, tfidf_matrix = self._icd10_rows, self._icd10_vectorizer, self._icd10_matrix
        if not rows:
            return "暂无本地字典"

        query_vec = vectorizer.transform([dialogue])
        scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

        # 结合关键词直接命中加分
        scored_rows = []
        for idx, r in enumerate(rows):
            kw_bonus = sum(0.15 for kw in r[3].split(",") if kw and kw in dialogue)
            total_score = float(scores[idx]) + kw_bonus
            scored_rows.append((total_score, r))

        scored_rows.sort(key=lambda x: x[0], reverse=True)
        top_candidates = [item[1] for item in scored_rows[:top_k]]

        return "\n".join(
            [f"- [{c[0]}] {c[2]} ({c[1]} | 症状关联: {c[3]})" for c in top_candidates]
        )

    def retrieve_clinical_guidelines(self, query_text: str, top_k: int = 3) -> List[Dict]:
        """检索与当前用户健康档案、症状描述及提及药物高度相关的用药安全规则"""
        rows = self._fetch_table(
            "SELECT rule_id, category, trigger_keywords, guideline_content, safe_alternative, source_citation, verified FROM clinical_guidelines"
        )
        if not rows:
            return []

        docs = [f"{r[1]} {r[2].replace(',', ' ')} {r[3]}" for r in rows]
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3))
        tfidf_matrix = vectorizer.fit_transform(docs + [query_text])
        scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

        scored_rules = []
        for idx, r in enumerate(rows):
            kw_hits = sum(1 for kw in r[2].split(",") if kw and kw in query_text)
            total_score = float(scores[idx]) + kw_hits * 0.25
            if total_score > 0.08:
                scored_rules.append((total_score, {
                    "rule_id": r[0],
                    "category": r[1],
                    "content": r[3],
                    "safe_alternative": r[4],
                    "citation": r[5],
                    "verified": bool(r[6]),
                    "score": round(total_score, 3)
                }))

        scored_rules.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored_rules[:top_k]]

rag_engine = ClinicalRAGEngine()