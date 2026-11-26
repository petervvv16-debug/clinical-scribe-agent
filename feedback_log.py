"""跨会话反馈信号记录：事实核查失败、RAG 未命中但仍给出提醒、用户保存前手动修改等，供后续人工归纳为规则候选（不自动写回 clinical_guidelines）。"""
import sqlite3
from datetime import datetime
from db_init import DB_PATH


def init_feedback_log_table(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_feedback_log (
            feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            profile_id TEXT,
            feedback_type TEXT,
            source_node TEXT,
            input_text TEXT,
            model_output TEXT,
            detail TEXT,
            resolved INTEGER DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()


def log_feedback(profile_id: str, feedback_type: str, source_node: str, input_text: str, model_output: str, detail: str, db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """INSERT INTO agent_feedback_log
           (created_at, profile_id, feedback_type, source_node, input_text, model_output, detail)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), profile_id, feedback_type, source_node, input_text, model_output, detail)
    )
    conn.commit()
    conn.close()
