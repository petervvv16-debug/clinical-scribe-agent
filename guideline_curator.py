"""将待处理的 rag_miss 反馈信号归纳为候选用药安全规则；候选不会自动生效，必须人工审批后才写入 clinical_guidelines（且依然标记 verified=0）。"""
import sqlite3
from datetime import datetime
from typing import List

from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage

from agent_core import llm
from db_init import DB_PATH


def init_guideline_candidates_table():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS guideline_candidates (
            candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            category TEXT,
            trigger_keywords TEXT,
            guideline_content TEXT,
            safe_alternative TEXT,
            source_citation TEXT,
            rationale TEXT,
            source_feedback_ids TEXT,
            status TEXT DEFAULT 'pending'
        )
    """)
    conn.commit()
    conn.close()


class GuidelineCandidate(BaseModel):
    category: str = Field(description="规则分类，如'药物相互作用-圣约翰草与激素类药物'")
    trigger_keywords: str = Field(description="逗号分隔的触发关键词，用于后续检索匹配")
    guideline_content: str = Field(description="规则正文：清楚描述相互作用机制与潜在后果，不得捏造具体研究数据或统计数字")
    safe_alternative: str = Field(description="可参考的替代方案或建议方向，不是具体处方")
    source_citation: str = Field(description="建议的核实方向（如'XX药品说明书【药物相互作用】项'），仅供人工后续核实参考，不代表已核实")
    rationale: str = Field(description="为什么认为需要新增这条规则，依据了哪些反馈场景")
    source_feedback_ids: List[int] = Field(default_factory=list, description="对应的 agent_feedback_log.feedback_id 列表")


class GuidelineCandidateBatch(BaseModel):
    candidates: List[GuidelineCandidate] = Field(
        default_factory=list,
        description="归纳出的候选规则列表，相似反馈应合并成一条规则，无值得新增的规则时留空"
    )


def get_pending_rag_miss_feedback() -> list:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT feedback_id, created_at, input_text, detail
        FROM agent_feedback_log
        WHERE feedback_type = 'rag_miss' AND resolved = 0
        ORDER BY feedback_id
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows


def generate_guideline_candidates() -> GuidelineCandidateBatch:
    """对所有未处理的 rag_miss 反馈做一次批量归纳，草拟候选规则（不直接生效，需人工审核）"""
    rows = get_pending_rag_miss_feedback()
    if not rows:
        return GuidelineCandidateBatch(candidates=[])

    feedback_text = "\n\n".join(
        f"[反馈ID {r[0]}] 时间:{r[1]}\n原始描述:{r[2]}\n未匹配到本地规则的提醒详情:{r[3]}"
        for r in rows
    )

    prompt = f"""你是一名帮助维护用药安全规则库的助手。以下是系统运行中记录的"LLM 给出了用药安全提醒，但本地规则库里没有对应规则"的反馈案例。
请你归纳这些案例，为每一个值得沉淀为规则的、具有普遍性的用药/食物相互作用草拟一条候选规则条目，供人工审核后决定是否收录。

严格要求：
1. 相似或重复的反馈应合并成一条规则，不要重复生成。
2. source_citation 只能写"建议核实方向"，不得编造具体的文献名称、页码或编号当作已确认的出处。
3. guideline_content 只写清楚相互作用机制和潜在后果的客观描述，不得编造具体的临床研究数据或统计数字。
4. source_feedback_ids 必须准确对应到下面反馈案例里标注的反馈ID。
5. 如果某个反馈案例过于个性化、不具备普遍参考价值，可以不为它生成候选规则。

【待处理反馈案例】:
{feedback_text}
"""
    structured_llm = llm.with_structured_output(GuidelineCandidateBatch, method="function_calling")
    batch = structured_llm.invoke([
        SystemMessage(content="你是用药安全规则库维护助手，只负责草拟候选规则供人工审核，不自己决定规则是否采信。"),
        HumanMessage(content=prompt)
    ])

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    touched_feedback_ids = set()
    for c in batch.candidates:
        cursor.execute(
            """INSERT INTO guideline_candidates
               (created_at, category, trigger_keywords, guideline_content, safe_alternative, source_citation, rationale, source_feedback_ids, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending')""",
            (now_str, c.category, c.trigger_keywords, c.guideline_content, c.safe_alternative, c.source_citation,
             c.rationale, ",".join(str(i) for i in c.source_feedback_ids))
        )
        touched_feedback_ids.update(c.source_feedback_ids)

    if touched_feedback_ids:
        placeholders = ",".join("?" for _ in touched_feedback_ids)
        cursor.execute(
            f"UPDATE agent_feedback_log SET resolved = 1 WHERE feedback_id IN ({placeholders})",
            tuple(touched_feedback_ids)
        )

    conn.commit()
    conn.close()
    return batch


def get_pending_candidates() -> list:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT candidate_id, created_at, category, trigger_keywords, guideline_content,
               safe_alternative, source_citation, rationale, source_feedback_ids
        FROM guideline_candidates WHERE status = 'pending' ORDER BY candidate_id DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows


def _next_rule_id() -> str:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT rule_id FROM clinical_guidelines")
    existing_ids = [row[0] for row in cursor.fetchall()]
    conn.close()
    nums = [int(rid[1:]) for rid in existing_ids if rid[1:].isdigit()]
    return f"G{(max(nums) + 1 if nums else 1):03d}"


def approve_candidate(candidate_id: int):
    """人工批准：写入 clinical_guidelines，但依然保持 verified=0（批准只代表值得被检索参考，不代表医学内容已核实）"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """SELECT category, trigger_keywords, guideline_content, safe_alternative, source_citation
           FROM guideline_candidates WHERE candidate_id = ?""",
        (candidate_id,)
    )
    row = cursor.fetchone()
    if row:
        new_rule_id = _next_rule_id()
        cursor.execute(
            """INSERT INTO clinical_guidelines
               (rule_id, category, trigger_keywords, guideline_content, safe_alternative, source_citation, verified)
               VALUES (?, ?, ?, ?, ?, ?, 0)""",
            (new_rule_id, row[0], row[1], row[2], row[3], row[4])
        )
        cursor.execute("UPDATE guideline_candidates SET status = 'approved' WHERE candidate_id = ?", (candidate_id,))
        conn.commit()
    conn.close()


def reject_candidate(candidate_id: int):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("UPDATE guideline_candidates SET status = 'rejected' WHERE candidate_id = ?", (candidate_id,))
    conn.commit()
    conn.close()
