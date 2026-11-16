import os
import sqlite3
from typing import TypedDict, List, Optional, Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import SystemMessage, HumanMessage
from rag_engine import rag_engine

load_dotenv()

def get_llm():
    provider = os.getenv("MODEL_PROVIDER", "deepseek").lower()
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0)
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model="deepseek-chat",
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
            temperature=0
        )

llm = get_llm()

# --- 1. 定义强类型数据结构 ---
# 注意：本工具定位为个人健康记录与用药安全提醒助手，不做诊断、不开处方。
# 以下模型刻意不包含诊断结论字段（如 ICD 编码）或具体处方字段（药品剂量/频次的医嘱）。
class SymptomLog(BaseModel):
    symptom_description: str = Field(description="症状描述：部位、性质、持续时间、诱因等，转化为清晰自然语言，不使用诊断性断言")
    self_measured_data: str = Field(description="用户自行测量/记录的客观数据，如体温、血压、心率等，若未提及写'未记录'")
    possible_related_factors: str = Field(description="可能相关的因素，如近期用药/处方、饮食、饮酒、睡眠、既往病史等，仅作关联记录，不做诊断推断")
    self_care_suggestions: str = Field(description="通用、非处方级别的自我护理建议（如休息、多饮水、物理降温），严禁给出具体药品名称+剂量+频次的处方级建议")

class FactCheckResult(BaseModel):
    passed: bool = Field(description="健康记录是否完全忠实于用户原始描述且无细节遗漏或捏造")
    critique: str = Field(description="若未通过，指出具体遗漏或捏造的细节；若通过写'校验通过'")

class SafetyAlert(BaseModel):
    risk_title: str = Field(description="风险简述，如'双硫仑样反应高危风险'")
    detail: str = Field(description="具体冲突机制与潜在后果分析")
    guideline_citation: str = Field(description="引用的临床指南依据出处")

class SafetyCheckResult(BaseModel):
    risk_alerts: List[SafetyAlert] = Field(
        default_factory=list,
        description="潜在用药/症状冲突风险提醒列表，无则为空"
    )
    tracking_suggestions: List[str] = Field(
        default_factory=list,
        description="建议用户后续补充记录的信息列表，无则为空"
    )

class AdvisoryRecommendation(BaseModel):
    concern_title: str = Field(description="风险关注点标题")
    what_to_avoid: str = Field(description="建议避免的具体药物组合或行为（描述性说明，不替用户开具新药方）")
    talking_points_for_doctor: str = Field(description="建议用户主动和医生/药师沟通确认的要点")
    general_guidance: str = Field(description="通用、非处方级别的安全建议，不包含具体药品名称+剂量的处方信息")

# --- 2. 定义 LangGraph 全局状态 ---
class AssistantState(TypedDict):
    profile_id: str
    user_narrative: str
    user_profile: Optional[str]
    related_topics: Optional[str]
    retrieved_guidelines: List[dict]
    symptom_log: Optional[SymptomLog]
    retry_count: int
    critique_feedback: Optional[str]
    execution_trace: List[str]
    risk_alerts: List[SafetyAlert]
    tracking_suggestions: List[str]
    advisory: Optional[AdvisoryRecommendation]

# --- 3. 定义图节点 ---
def retrieve_context_node(state: AssistantState) -> dict:
    """节点 1：调取用户个人健康档案，并执行症状知识与用药安全指南 RAG 检索"""
    conn = sqlite3.connect("clinic.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM profiles WHERE profile_id = ?", (state["profile_id"],))
    row = cursor.fetchone()
    conn.close()

    if row:
        profile = f"姓名:{row[1]}, 年龄:{row[2]}, 性别:{row[3]}, 过敏史:{row[4]}, 既往慢性病:{row[5]}, 当前用药:{row[6]}"
    else:
        profile = "新建档案，暂无历史记录。"

    related_topics = rag_engine.retrieve_icd10_candidates(state["user_narrative"], top_k=6)
    rag_query = f"{profile} {state['user_narrative']}"
    guidelines = rag_engine.retrieve_clinical_guidelines(rag_query, top_k=3)

    trace = list(state.get("execution_trace", []))
    trace.append(f"🔍 [知识检索] 召回 {len(guidelines)} 条关联用药安全规则，匹配 Top-6 相关健康话题（仅作术语/关联参考，不构成诊断）")

    return {
        "user_profile": profile,
        "related_topics": related_topics,
        "retrieved_guidelines": guidelines,
        "retry_count": 0,
        "critique_feedback": None,
        "execution_trace": trace
    }

def extract_symptom_log_node(state: AssistantState) -> dict:
    """节点 2：生成结构化个人健康记录（支持接收反思反馈进行重写）"""
    feedback_section = ""
    if state.get("critique_feedback"):
        feedback_section = f"\n⚠️【上轮质检打回修改意见，请务必修正】：{state['critique_feedback']}\n"

    prompt = f"""你是一名帮助用户整理个人健康记录的助手。请根据用户的自述生成规范、零幻觉的健康记录条目。
严格要求：
1. 不得给出任何诊断结论、不得使用确定性诊断用语（如"你患有XX病"），只做症状与情况的客观整理。
2. 不得给出具体药品名称+剂量+频次的处方级建议；自我护理建议仅限于休息、饮水、物理方法等通用常识。
3. 将用户口语转化为清晰自然语言（如"心口突突跳"→"心悸"），但不作为诊断术语使用。
4. 完整保留用户描述中出现的体温、血压、心率等自测数据及已提及的药品/处方信息，严禁捏造未提及的数据。
5. 以下是检索到的相关健康话题，仅用于帮助你更准确地转述症状类别，不要在输出中直接下诊断结论：
{state['related_topics']}
{feedback_section}
【用户自述】:
{state['user_narrative']}
"""
    structured_llm = llm.with_structured_output(SymptomLog, method="function_calling")
    log = structured_llm.invoke([HumanMessage(content=prompt)])

    trace = list(state.get("execution_trace", []))
    attempt = state.get("retry_count", 0) + 1
    trace.append(f"📝 [记录生成] 第 {attempt} 次生成健康记录草稿")

    return {"symptom_log": log, "retry_count": attempt, "execution_trace": trace}

def fact_verify_node(state: AssistantState) -> dict:
    """节点 3：事实一致性自检（防幻觉与数值遗漏校验）"""
    log = state["symptom_log"]
    prompt = f"""请严格核对以下生成的健康记录是否完全忠实于用户原始描述：
1. 检查用户明确提到的体温、血压、心率、过敏/饮酒史或已提及的药品/处方是否被遗漏。
2. 检查记录中是否捏造了用户未提及的检查结果或药品信息。
3. 检查是否出现了不应有的确定性诊断用语或处方级剂量建议。

【用户原始描述】:
{state['user_narrative']}

【生成的健康记录】:
症状描述: {log.symptom_description}
自测数据: {log.self_measured_data}
可能相关因素: {log.possible_related_factors}
自我护理建议: {log.self_care_suggestions}
"""
    verify_llm = llm.with_structured_output(FactCheckResult, method="function_calling")
    check = verify_llm.invoke([HumanMessage(content=prompt)])

    trace = list(state.get("execution_trace", []))
    if check.passed:
        trace.append("✅ [事实验证] 健康记录核查通过，无数值遗漏或幻觉")
    else:
        trace.append(f"🔄 [自愈反思] 发现问题并打回重写：{check.critique}")

    return {"critique_feedback": None if check.passed else check.critique, "execution_trace": trace}

def safety_check_node(state: AssistantState) -> dict:
    """节点 4：循证用药安全提醒（结合 RAG 指南排查潜在冲突，仅作提醒，不替代医生判断）"""
    log = state["symptom_log"]
    guidelines_text = "\n".join(
        [f"- [{g['rule_id']}] {g['category']}: {g['content']} (依据: {g['citation']}{'' if g.get('verified') else '，⚠️未经执业医生审核'})"
         for g in state["retrieved_guidelines"]]
    ) or "暂无命中特定本地规则，请依据通用药理学常识审查。"

    prompt = f"""你是一名用药安全提醒助手，帮助用户发现潜在用药/症状冲突风险，供其与医生或药师沟通参考，你本身不做诊疗决定。
请结合【用户健康档案】、【本次健康记录】及【检索到的安全规则】，排查是否存在潜在用药禁忌或需要用户留意补充记录的信息。

【用户健康档案】:
{state['user_profile']}

【用户原始描述】:
{state['user_narrative']}

【本次健康记录】:
- 症状描述: {log.symptom_description}
- 自测数据: {log.self_measured_data}
- 可能相关因素: {log.possible_related_factors}
- 自我护理建议: {log.self_care_suggestions}

【RAG 召回的安全规则依据】:
{guidelines_text}

要求：若发现潜在冲突（过敏冲突、交叉过敏、酒精相互作用、妊娠期/慢病禁忌等），必须在 `guideline_citation` 中标注对应依据出处，且语气为"提醒用户注意/建议咨询医生"，不得使用"拦截处方""医嘱"等暗示你在行使医疗职权的措辞。
"""
    safety_llm = llm.with_structured_output(SafetyCheckResult, method="function_calling")
    res = safety_llm.invoke([
        SystemMessage(content="你是用药安全提醒助手，发现潜在高危冲突时必须清晰提醒用户并附带依据，但始终强调这不是诊疗意见。"),
        HumanMessage(content=prompt)
    ])

    trace = list(state.get("execution_trace", []))
    if res.risk_alerts:
        trace.append(f"🚨 [安全提醒] 发现 {len(res.risk_alerts)} 项潜在用药风险，生成沟通建议")
    else:
        trace.append("🛡️ [安全提醒] 未发现已知冲突")

    return {
        "risk_alerts": res.risk_alerts,
        "tracking_suggestions": res.tracking_suggestions,
        "advisory": None,
        "execution_trace": trace
    }

def generate_advisory_node(state: AssistantState) -> dict:
    """节点 5：生成与医生/药师沟通的建议要点（不生成具体处方）"""
    log = state["symptom_log"]
    alerts_str = "\n".join([f"- {a.risk_title}: {a.detail}" for a in state["risk_alerts"]])
    ref_alts = "\n".join([f"- {g['safe_alternative']} ({g['citation']})" for g in state["retrieved_guidelines"]])

    prompt = f"""用户当前记录触发了潜在用药安全提醒。请生成一份帮助用户与医生/药师沟通的建议要点，严禁给出具体药品名称+剂量+频次的处方级方案。

【用户健康档案】: {state['user_profile']}
【本次记录概况】: {log.symptom_description}
【相关因素/已提及药物】: {log.possible_related_factors}
【触发的潜在风险】:
{alerts_str}

【安全规则参考方向（仅作背景参考，不要直接照搬为处方）】:
{ref_alts}

要求：
1. `what_to_avoid` 只描述应避免的药物类别/行为组合，不给出替代药物的具体剂量。
2. `talking_points_for_doctor` 用简洁要点列出用户应主动和医生/药师确认的问题。
3. `general_guidance` 仅给出非处方级别的通用建议。
"""
    advisory_llm = llm.with_structured_output(AdvisoryRecommendation, method="function_calling")
    advisory = advisory_llm.invoke([HumanMessage(content=prompt)])

    trace = list(state.get("execution_trace", []))
    trace.append(f"💬 [沟通建议] 已生成供医生/药师沟通的要点：{advisory.concern_title}")

    return {"advisory": advisory, "execution_trace": trace}

# --- 4. 定义条件路由逻辑 ---
def route_after_verification(state: AssistantState) -> Literal["extract_symptom_log", "safety_check"]:
    if state.get("critique_feedback") and state.get("retry_count", 0) < 2:
        return "extract_symptom_log"
    return "safety_check"

def route_after_safety_check(state: AssistantState) -> Literal["generate_advisory", "__end__"]:
    if state.get("risk_alerts"):
        return "generate_advisory"
    return END

# --- 5. 编译循环有向状态图 ---
def build_health_assistant_graph():
    workflow = StateGraph(AssistantState)

    workflow.add_node("retrieve_context", retrieve_context_node)
    workflow.add_node("extract_symptom_log", extract_symptom_log_node)
    workflow.add_node("fact_verify", fact_verify_node)
    workflow.add_node("safety_check", safety_check_node)
    workflow.add_node("generate_advisory", generate_advisory_node)

    workflow.add_edge(START, "retrieve_context")
    workflow.add_edge("retrieve_context", "extract_symptom_log")
    workflow.add_edge("extract_symptom_log", "fact_verify")

    # 条件边 1：事实核查失败则打回重写，通过则进入安全提醒检查
    workflow.add_conditional_edges(
        "fact_verify",
        route_after_verification,
        {
            "extract_symptom_log": "extract_symptom_log",
            "safety_check": "safety_check"
        }
    )

    # 条件边 2：检测到潜在风险则自动路由至沟通建议节点，无风险则直接结束
    workflow.add_conditional_edges(
        "safety_check",
        route_after_safety_check,
        {
            "generate_advisory": "generate_advisory",
            END: END
        }
    )

    workflow.add_edge("generate_advisory", END)

    return workflow.compile(checkpointer=MemorySaver())

health_assistant_app = build_health_assistant_graph()
