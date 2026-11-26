import os
import sqlite3
import json
from typing import TypedDict, List, Optional, Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import SystemMessage, HumanMessage
from rag_engine import rag_engine
from feedback_log import log_feedback
from db_init import DB_PATH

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

def alerts_without_local_guideline_support(alerts: List[SafetyAlert], guidelines: List[dict]) -> List[SafetyAlert]:
    """逐条判断每个风险提醒的引用出处是否真的来自本次检索到的本地规则，而不是看整批规则列表是否为空"""
    unmatched = []
    for alert in alerts:
        citation = alert.guideline_citation or ""
        matched = any(
            (g.get("citation") and g["citation"] in citation) or (g.get("rule_id") and g["rule_id"] in citation)
            for g in guidelines
        )
        if not matched:
            unmatched.append(alert)
    return unmatched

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
def get_profile_text(profile_id: str) -> str:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM profiles WHERE profile_id = ?", (profile_id,))
    row = cursor.fetchone()
    conn.close()

    if row:
        return f"姓名:{row[1]}, 年龄:{row[2]}, 性别:{row[3]}, 过敏史:{row[4]}, 既往慢性病:{row[5]}, 当前用药:{row[6]}"
    return "新建档案，暂无历史记录。"

def retrieve_context_node(state: AssistantState) -> dict:
    """节点 1：调取用户个人健康档案，并执行症状知识与用药安全指南 RAG 检索"""
    profile = get_profile_text(state["profile_id"])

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
        log_feedback(
            profile_id=state["profile_id"],
            feedback_type="fact_check_fail",
            source_node="extract_symptom_log",
            input_text=state["user_narrative"],
            model_output=log.model_dump_json(),
            detail=check.critique
        )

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
        unmatched_alerts = alerts_without_local_guideline_support(res.risk_alerts, state["retrieved_guidelines"])
        if unmatched_alerts:
            log_feedback(
                profile_id=state["profile_id"],
                feedback_type="rag_miss",
                source_node="safety_check",
                input_text=state["user_narrative"],
                model_output=json.dumps([a.model_dump() for a in unmatched_alerts], ensure_ascii=False),
                detail=f"以下 {len(unmatched_alerts)} 条提醒的引用出处未匹配到任何本次检索到的本地规则，可能需要补充对应规则：" +
                       "；".join(a.risk_title for a in unmatched_alerts)
            )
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

# --- 6. 体检报告解读（独立于症状记录流程，复用同一套事实核查 + 用药安全 RAG） ---
class AbnormalIndicator(BaseModel):
    item_name: str = Field(description="体检指标名称，如'谷丙转氨酶(ALT)'")
    reported_value: str = Field(description="报告原文中的数值与单位")
    reference_range: str = Field(description="报告中给出的参考范围，若未提及写'未提供'")
    deviation: str = Field(description="客观描述，如'偏高'/'偏低'/'临界'，严禁使用确定性诊断用语")

class ReportIndicators(BaseModel):
    abnormal_indicators: List[AbnormalIndicator] = Field(
        default_factory=list,
        description="仅摘录报告原文中明确标注异常/超出参考范围的指标，严禁捏造报告未提及的指标"
    )
    lifestyle_suggestions: List[str] = Field(
        default_factory=list,
        description="通用、非处方级别的生活方式建议（饮食/运动/作息/复查频率等）"
    )

class ReportSafetyCheckResult(BaseModel):
    risk_alerts: List[SafetyAlert] = Field(
        default_factory=list,
        description="结合用户过敏史/既往慢病/当前用药，体检异常指标与现有用药之间的潜在冲突提醒，无则为空"
    )
    talking_points_for_doctor: List[str] = Field(
        default_factory=list,
        description="建议用户主动和医生沟通确认的问题要点"
    )

def _format_guidelines(guidelines: List[dict]) -> str:
    text = "\n".join(
        f"- [{g['rule_id']}] {g['category']}: {g['content']} (依据: {g['citation']}{'' if g.get('verified') else '，⚠️未经执业医生审核'})"
        for g in guidelines
    )
    return text or "暂无命中特定本地规则，请依据通用医学常识审查。"

def _format_indicators(indicators: ReportIndicators) -> str:
    text = "\n".join(
        f"- {i.item_name}: {i.reported_value}（参考范围: {i.reference_range}，{i.deviation}）"
        for i in indicators.abnormal_indicators
    )
    return text or "本次报告未发现明显异常指标"

def extract_report_indicators(report_text: str, critique_feedback: Optional[str] = None) -> ReportIndicators:
    feedback_section = f"\n⚠️【上轮质检打回修改意见，请务必修正】：{critique_feedback}\n" if critique_feedback else ""
    prompt = f"""你是一名帮助用户解读个人体检报告的助手。请仅摘录报告原文中明确标注为异常/超出参考范围的指标，并给出通用生活方式建议。
严格要求：
1. abnormal_indicators 只能摘录报告原文中明确写出的指标名称、数值、单位、参考范围，严禁捏造报告中没有的指标或数值。
2. deviation 字段只做客观描述（偏高/偏低/临界等），不得使用确定性诊断用语（如"你患有XX病"）。
3. lifestyle_suggestions 仅限于饮食、运动、作息、复查频率等通用建议，严禁给出具体药品名称+剂量+频次。
{feedback_section}
【体检报告原文（可能包含 OCR/解析噪音，请忽略明显乱码片段）】:
{report_text}
"""
    structured_llm = llm.with_structured_output(ReportIndicators, method="function_calling")
    return structured_llm.invoke([HumanMessage(content=prompt)])

def verify_report_indicators(report_text: str, indicators: ReportIndicators) -> FactCheckResult:
    prompt = f"""请严格核对以下从体检报告中提取的异常指标是否完全忠实于原文：
1. 每一条指标的名称、数值、参考范围是否确实出现在原文中，不得有捏造。
2. 是否遗漏了原文中明显标注为异常/偏高/偏低/箭头标注的指标。

【体检报告原文】:
{report_text}

【提取的异常指标】:
{_format_indicators(indicators)}
"""
    verify_llm = llm.with_structured_output(FactCheckResult, method="function_calling")
    return verify_llm.invoke([HumanMessage(content=prompt)])

def check_report_medication_safety(
    profile_text: str, indicators: ReportIndicators, guidelines: List[dict]
) -> ReportSafetyCheckResult:
    prompt = f"""你是一名用药安全提醒助手，帮助用户发现体检异常指标与当前用药之间的潜在冲突，供其与医生/药师沟通参考，你本身不做诊疗决定。

【用户健康档案】:
{profile_text}

【本次体检异常指标】:
{_format_indicators(indicators)}

【检索到的用药安全规则参考】:
{_format_guidelines(guidelines)}

要求：若发现潜在冲突（如肝肾功能异常需调整相关药物、电解质异常与某类药物相互作用等），必须在 guideline_citation 中标注依据出处，且语气为"提醒用户注意/建议咨询医生"，不得使用"拦截处方""医嘱"等暗示你在行使医疗职权的措辞。若无明显冲突，risk_alerts 留空。
"""
    safety_llm = llm.with_structured_output(ReportSafetyCheckResult, method="function_calling")
    return safety_llm.invoke([
        SystemMessage(content="你是用药安全提醒助手，发现潜在冲突时必须清晰提醒用户并附带依据，但始终强调这不是诊疗意见。"),
        HumanMessage(content=prompt)
    ])

def analyze_health_report(report_text: str, profile_id: str) -> dict:
    """体检报告解读主流程：摘录异常指标（带事实核查自愈重试）→ 结合档案与 RAG 做用药安全交叉核查"""
    profile_text = get_profile_text(profile_id)
    guidelines = rag_engine.retrieve_clinical_guidelines(f"{profile_text} {report_text}", top_k=5)

    trace = []
    critique_feedback = None
    indicators = extract_report_indicators(report_text)
    for attempt in range(1, 3):
        if attempt > 1:
            indicators = extract_report_indicators(report_text, critique_feedback)
        trace.append(f"📝 [报告解读] 第 {attempt} 次生成异常指标摘录")

        check = verify_report_indicators(report_text, indicators)
        if check.passed:
            trace.append("✅ [事实验证] 异常指标核查通过，无捏造或遗漏")
            break
        trace.append(f"🔄 [自愈反思] 发现问题并打回重写：{check.critique}")
        log_feedback(
            profile_id=profile_id,
            feedback_type="report_fact_check_fail",
            source_node="extract_report_indicators",
            input_text=report_text,
            model_output=indicators.model_dump_json(),
            detail=check.critique
        )
        critique_feedback = check.critique

    safety_result = check_report_medication_safety(profile_text, indicators, guidelines)
    if safety_result.risk_alerts:
        trace.append(f"🚨 [安全提醒] 发现 {len(safety_result.risk_alerts)} 项体检指标与用药的潜在冲突")
        unmatched_alerts = alerts_without_local_guideline_support(safety_result.risk_alerts, guidelines)
        if unmatched_alerts:
            log_feedback(
                profile_id=profile_id,
                feedback_type="rag_miss",
                source_node="check_report_medication_safety",
                input_text=report_text,
                model_output=json.dumps([a.model_dump() for a in unmatched_alerts], ensure_ascii=False),
                detail=f"以下 {len(unmatched_alerts)} 条提醒的引用出处未匹配到任何本次检索到的本地规则，可能需要补充对应规则：" +
                       "；".join(a.risk_title for a in unmatched_alerts)
            )
    else:
        trace.append("🛡️ [安全提醒] 未发现已知冲突")

    return {
        "indicators": indicators,
        "safety_result": safety_result,
        "retrieved_guidelines": guidelines,
        "execution_trace": trace
    }

