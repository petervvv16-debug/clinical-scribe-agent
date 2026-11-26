import os
import sqlite3
from datetime import datetime
import streamlit as st
from db_init import init_database, DB_PATH
from agent_core import health_assistant_app, analyze_health_report
from asr_engine import transcribe_audio_bytes
from report_engine import extract_report_text
from feedback_log import init_feedback_log_table, log_feedback
from guideline_curator import (
    init_guideline_candidates_table, generate_guideline_candidates,
    get_pending_candidates, approve_candidate, reject_candidate
)

st.set_page_config(
    page_title="AI 个人健康与用药安全助手",
    page_icon="💊",
    layout="wide"
)

st.markdown("""
<style>
/* 柔和医疗健康主题渐变背景 + 浅层光晕 */
.stApp {
    background:
        radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.14) 0%, transparent 38%),
        radial-gradient(circle at 88% 18%, rgba(45, 212, 191, 0.12) 0%, transparent 40%),
        radial-gradient(circle at 50% 90%, rgba(99, 102, 241, 0.08) 0%, transparent 45%),
        linear-gradient(135deg, #f0f7ff 0%, #f5fbf9 52%, #eef4ff 100%);
    background-attachment: fixed;
}

/* 顶部系统栏透明，避免纯白横条割裂背景 */
header[data-testid="stHeader"] {
    background: transparent;
}

/* 卡片、表单与折叠面板改为半透明白底 + 轻阴影，突出层次感 */
div[data-testid="stVerticalBlockBorderWrapper"] > div,
div[data-testid="stForm"],
div[data-testid="stExpander"] details {
    background-color: rgba(255, 255, 255, 0.86);
    backdrop-filter: blur(8px);
    border-radius: 14px;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
}

/* 输入框与下拉框保持清爽纯白底，确保可读性 */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
textarea {
    background-color: rgba(255, 255, 255, 0.95) !important;
}
</style>
""", unsafe_allow_html=True)

if not os.path.exists(DB_PATH):
    init_database()

def init_journal_table():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS health_journal (
            entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id TEXT,
            profile_name TEXT,
            symptom_description TEXT,
            self_measured_data TEXT,
            possible_related_factors TEXT,
            self_care_suggestions TEXT,
            safety_alerts TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()

init_journal_table()
init_feedback_log_table()
init_guideline_candidates_table()

def get_profiles():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT profile_id, name, age, gender, allergies, chronic_diseases, current_medications FROM profiles")
    rows = cursor.fetchall()
    conn.close()
    return rows

def add_profile(name, age, gender, allergies, chronic, meds):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT profile_id FROM profiles")
    existing_ids = [row[0] for row in cursor.fetchall()]
    nums = [int(pid[1:]) for pid in existing_ids if pid[1:].isdigit()]
    new_id = f"P{(max(nums) + 1 if nums else 1):03d}"
    cursor.execute(
        "INSERT INTO profiles (profile_id, name, age, gender, allergies, chronic_diseases, current_medications) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (new_id, name, age, gender, allergies, chronic, meds)
    )
    conn.commit()
    conn.close()
    return new_id

def update_profile(profile_id, name, age, gender, allergies, chronic, meds):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE profiles SET name=?, age=?, gender=?, allergies=?, chronic_diseases=?, current_medications=? WHERE profile_id=?",
        (name, age, gender, allergies, chronic, meds, profile_id)
    )
    conn.commit()
    conn.close()

def update_profile_basic(profile_id, name, age, gender):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE profiles SET name=?, age=?, gender=? WHERE profile_id=?",
        (name, age, gender, profile_id)
    )
    conn.commit()
    conn.close()

def update_profile_health_fields(profile_id, allergies, chronic, meds):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE profiles SET allergies=?, chronic_diseases=?, current_medications=? WHERE profile_id=?",
        (allergies.strip() or "无", chronic.strip() or "无", meds.strip() or "无", profile_id)
    )
    conn.commit()
    conn.close()

def on_health_profile_change(pid):
    allergies = st.session_state.get(f"rt_allergies_{pid}", "")
    chronic = st.session_state.get(f"rt_chronic_{pid}", "")
    meds = st.session_state.get(f"rt_meds_{pid}", "")
    update_profile_health_fields(pid, allergies, chronic, meds)
    st.session_state["rt_profile_saved"] = True

def save_journal_entry(profile_id, profile_name, desc, measured, factors, care, alerts):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO health_journal
        (profile_id, profile_name, symptom_description, self_measured_data, possible_related_factors, self_care_suggestions, safety_alerts, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (profile_id, profile_name, desc, measured, factors, care, alerts, now_str))
    conn.commit()
    conn.close()

if "narrative_text" not in st.session_state:
    st.session_state["narrative_text"] = ""

def delete_journal_entry(entry_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM health_journal WHERE entry_id = ?", (entry_id,))
    conn.commit()
    conn.close()

ADVERSE_REACTION_OPTIONS = [
    "恶心", "呕吐", "腹泻", "皮疹/瘙痒", "头晕", "心悸",
    "呼吸困难", "面部潮红", "嗜睡/乏力", "口干", "耳鸣", "视物模糊", "水肿"
]

# --- 顶部标题区 ---
st.title("💊 AI 个人健康与用药安全助手")
st.caption("循环反思状态机 (LangGraph) + 用药安全规则 RAG 溯源提醒")
st.warning(
    "⚠️ 本工具仅用于个人健康记录整理与潜在用药冲突提醒，**不提供医学诊断，也不开具处方**。"
    "所有提醒均为 AI 基于公开资料自动生成、尚未经执业医生逐条审核，仅供参考。如有不适或用药疑问，请及时咨询执业医师或药师。"
)
st.divider()

profiles = get_profiles()
profile_options = {f"{p[0]} - {p[1]} ({p[2]}岁 / {p[3]})": p for p in profiles}
profile_labels = list(profile_options.keys())

col_left, col_right = st.columns([1, 1.25], gap="large")

with col_left:
    st.subheader("🎙️ 1. 症状与用药情况输入")

    default_index = 0
    remembered_id = st.session_state.get("selected_profile_id")
    if remembered_id:
        for i, label in enumerate(profile_labels):
            if label.startswith(f"{remembered_id} -"):
                default_index = i
                break

    selected_label = st.selectbox("当前记录对象（本人/家人）", profile_labels, index=default_index)
    selected_profile = profile_options[selected_label]
    profile_id, profile_name = selected_profile[0], selected_profile[1]
    st.session_state["selected_profile_id"] = profile_id

    if st.session_state.pop("rt_profile_saved", False):
        st.toast("✅ 个人健康档案已实时保存", icon="💾")

    with st.container(border=True):
        st.markdown(
            "**📋 个人健康档案** "
            "<span style='color:#6b7280;font-size:0.85em;'>（直接编辑，回车或失焦后自动实时保存）</span>",
            unsafe_allow_html=True,
        )
        st.text_input(
            "过敏史",
            value=selected_profile[4],
            key=f"rt_allergies_{profile_id}",
            on_change=on_health_profile_change,
            args=(profile_id,),
            placeholder="如：青霉素过敏，无则填 无",
        )
        st.text_input(
            "既往慢病",
            value=selected_profile[5],
            key=f"rt_chronic_{profile_id}",
            on_change=on_health_profile_change,
            args=(profile_id,),
            placeholder="如：高血压、糖尿病，无则填 无",
        )
        st.text_input(
            "当前用药",
            value=selected_profile[6],
            key=f"rt_meds_{profile_id}",
            on_change=on_health_profile_change,
            args=(profile_id,),
            placeholder="如：盐酸倍他司汀，无则填 无",
        )

    with st.expander("✏️ 修改基本信息 / 新增家庭成员", expanded=False):
        tab_edit, tab_add = st.tabs(["修改基本信息", "➕ 新增家庭成员"])

        with tab_edit:
            with st.form(f"edit_profile_form_{profile_id}"):
                e_name = st.text_input("姓名", value=selected_profile[1], key=f"edit_name_{profile_id}")
                e_age = st.number_input("年龄", min_value=0, max_value=120, value=selected_profile[2], key=f"edit_age_{profile_id}")
                e_gender = st.selectbox("性别", ["男", "女"], index=0 if selected_profile[3] == "男" else 1, key=f"edit_gender_{profile_id}")
                if st.form_submit_button("💾 保存基本信息", use_container_width=True):
                    update_profile_basic(profile_id, e_name, e_age, e_gender)
                    st.session_state["selected_profile_id"] = profile_id
                    st.toast("✅ 基本信息已更新", icon="✏️")
                    st.rerun()

        with tab_add:
            with st.form("add_profile_form"):
                n_name = st.text_input("姓名", key="new_name")
                n_age = st.number_input("年龄", min_value=0, max_value=120, value=30, key="new_age")
                n_gender = st.selectbox("性别", ["男", "女"], key="new_gender")
                n_allergies = st.text_input("过敏史", value="无已知药物过敏", key="new_allergies")
                n_chronic = st.text_input("既往慢病", value="无", key="new_chronic")
                n_meds = st.text_input("当前用药", value="无", key="new_meds")
                if st.form_submit_button("➕ 新增档案", use_container_width=True):
                    if not n_name.strip():
                        st.warning("请填写姓名。")
                    else:
                        new_id = add_profile(n_name, n_age, n_gender, n_allergies, n_chronic, n_meds)
                        st.session_state["selected_profile_id"] = new_id
                        st.toast(f"✅ 已新增档案 {new_id} - {n_name}", icon="➕")
                        st.rerun()

    tab_mic, tab_upload, tab_reactions = st.tabs(["🎤 语音记录", "📁 上传录音文件", "⚠️ 不良反应"])

    with tab_mic:
        if hasattr(st, "audio_input"):
            mic_audio = st.audio_input("点击麦克风录制症状描述")
            if mic_audio is not None:
                if st.button("🔊 转录麦克风录音", use_container_width=True):
                    with st.spinner("Faster-Whisper 正在本地转录..."):
                        text = transcribe_audio_bytes(mic_audio.getvalue(), ".wav")
                        st.session_state["narrative_text"] = text
                        st.rerun()

    with tab_upload:
        uploaded_file = st.file_uploader("上传本地录音", type=["wav", "mp3", "m4a", "ogg"])
        if uploaded_file is not None:
            st.audio(uploaded_file)
            if st.button("🔊 转录上传的音频文件", use_container_width=True):
                with st.spinner("Faster-Whisper 正在解析音频流..."):
                    ext = os.path.splitext(uploaded_file.name)[1] or ".wav"
                    text = transcribe_audio_bytes(uploaded_file.getvalue(), ext)
                    st.session_state["narrative_text"] = text
                    st.rerun()

    with tab_reactions:
        selected_reactions = st.multiselect(
            "当前出现的不良反应（可多选，将一并提交给安全核查）",
            ADVERSE_REACTION_OPTIONS
        )
        other_reaction = st.text_input(
            "其他不良反应（上面未列出的可在此补充）",
            placeholder="如：手抖、心慌加重..."
        )

    narrative_input = st.text_area(
        "症状 / 用药情况描述",
        height=210,
        key="narrative_text",
        placeholder="可通过上方麦克风录音、上传音频，或在“⚠️ 不良反应”页签勾选当下的不良反应，描述你的症状、自测数据以及医生开具或自行使用的药物..."
    )

    run_btn = st.button("🚀 生成健康记录并检查用药安全", type="primary", use_container_width=True)

with col_right:
    st.subheader("📋 2. 健康记录草稿与安全提醒")

    if run_btn:
        if not narrative_input.strip():
            st.warning("请先输入或转录一段症状描述。")
        else:
            with st.spinner("Agent 正在执行安全规则检索、事实自愈核查与风险提醒..."):
                reaction_list = list(selected_reactions)
                if other_reaction.strip():
                    reaction_list.append(other_reaction.strip())
                full_narrative = narrative_input
                if reaction_list:
                    full_narrative += f"\n【当前出现的不良反应】：{'、'.join(reaction_list)}"

                config = {"configurable": {"thread_id": f"ui_{profile_id}_{datetime.now().timestamp()}"}}
                result = health_assistant_app.invoke(
                    {"profile_id": profile_id, "user_narrative": full_narrative},
                    config=config
                )
                st.session_state["last_result"] = result
                st.session_state["current_pid"] = profile_id
                st.session_state["current_pname"] = profile_name

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        log = res["symptom_log"]

        # 0. Agent 状态机推理轨迹展示
        with st.expander("🧠 查看 LangGraph 状态机推理轨迹与 RAG 命中详情", expanded=False):
            for step in res.get("execution_trace", []):
                st.markdown(f"- {step}")
            if res.get("retrieved_guidelines"):
                st.markdown("**命中的用药安全规则条目：**")
                for g in res["retrieved_guidelines"]:
                    review_tag = "" if g.get("verified") else " ⚠️ 未经执业医生审核，仅作AI辅助参考"
                    st.caption(f"• [{g['rule_id']}] {g['category']} (相关度: {g['score']}) — {g['citation']}{review_tag}")

        # 1. 用药安全提醒 + 指南溯源
        if res["risk_alerts"]:
            for alert in res["risk_alerts"]:
                st.error(
                    f"⚠️ **用药安全提醒：{alert.risk_title}**\n\n"
                    f"{alert.detail}\n\n"
                    f"📚 **参考依据**：`{alert.guideline_citation}`（AI 辅助提醒，非诊疗意见，建议与医生/药师确认）"
                )

            # 2. 与医生/药师沟通的建议要点
            advisory = res.get("advisory")
            if advisory:
                with st.container(border=True):
                    st.markdown(f"💬 **建议与医生/药师沟通：{advisory.concern_title}**")
                    st.markdown(f"- **建议避免**：{advisory.what_to_avoid}")
                    st.markdown(f"- **沟通要点**：{advisory.talking_points_for_doctor}")
                    st.markdown(f"- **通用建议**：{advisory.general_guidance}")
        else:
            st.success("✅ **用药安全初步检查通过**：结合个人档案与已知安全规则未发现明显冲突（仍建议以医生/药师意见为准）。")

        # 3. 记录完整性建议
        if res["tracking_suggestions"]:
            for tip in res["tracking_suggestions"]:
                st.warning(f"💡 **建议补充记录**：{tip}")

        # 4. 确认与保存（个人记录，非医院 EMR）
        st.markdown("#### 我的健康记录草稿（确认后保存）")
        with st.form("confirm_journal_form"):
            desc_edit = st.text_area("症状描述", value=log.symptom_description, height=80)
            measured_edit = st.text_area("自测数据", value=log.self_measured_data, height=68)
            factors_edit = st.text_area("可能相关因素", value=log.possible_related_factors, height=68)
            care_edit = st.text_area("自我护理建议", value=log.self_care_suggestions, height=85)

            confirm_btn = st.form_submit_button("✅ 确认保存到我的健康记录", use_container_width=True)
            if confirm_btn:
                diffs = []
                if desc_edit.strip() != log.symptom_description.strip():
                    diffs.append(f"症状描述：AI生成「{log.symptom_description}」→ 用户改为「{desc_edit}」")
                if measured_edit.strip() != log.self_measured_data.strip():
                    diffs.append(f"自测数据：AI生成「{log.self_measured_data}」→ 用户改为「{measured_edit}」")
                if factors_edit.strip() != log.possible_related_factors.strip():
                    diffs.append(f"可能相关因素：AI生成「{log.possible_related_factors}」→ 用户改为「{factors_edit}」")
                if care_edit.strip() != log.self_care_suggestions.strip():
                    diffs.append(f"自我护理建议：AI生成「{log.self_care_suggestions}」→ 用户改为「{care_edit}」")
                if diffs:
                    log_feedback(
                        profile_id=st.session_state["current_pid"],
                        feedback_type="journal_edit_diff",
                        source_node="confirm_journal_form",
                        input_text=res.get("user_narrative", ""),
                        model_output=log.model_dump_json(),
                        detail="\n".join(diffs)
                    )

                alerts_str = " | ".join([a.risk_title for a in res["risk_alerts"]]) if res["risk_alerts"] else "无"
                save_journal_entry(
                    st.session_state["current_pid"],
                    st.session_state["current_pname"],
                    desc_edit, measured_edit, factors_edit, care_edit, alerts_str
                )
                st.toast("🎉 已保存到我的健康记录！", icon="✅")
                st.success("记录已成功保存至本地数据库 `health_journal` 表。")
    else:
        st.info("👈 请在左侧选择记录对象并加载示例场景，体验 RAG 溯源提醒。")

st.divider()
st.subheader("📄 3. 体检报告解读与用药交叉核查")
st.caption(f"当前解读对象：{profile_name}（与上方「1. 症状与用药情况输入」选择的是同一人）")
st.warning("⚠️ 以下解读仅摘录报告原文中的异常指标并给出通用建议与潜在用药冲突提醒，不构成诊断，请以医生解读为准。")

report_file = st.file_uploader(
    "上传体检报告（PDF，或拍照/扫描的图片 JPG/PNG）",
    type=["pdf", "jpg", "jpeg", "png"],
    key="report_uploader"
)

if report_file is not None and st.button("🔍 解析报告并生成健康建议", use_container_width=True):
    with st.spinner("正在提取报告文字..."):
        try:
            report_text = extract_report_text(report_file.getvalue(), report_file.name)
        except Exception as e:
            report_text = ""
            st.error(f"报告解析失败：{e}（图片 OCR 需要本机已安装 Tesseract）")

    if not report_text.strip():
        st.warning(
            "未能从文件中提取到文字。如果上传的是扫描版 PDF（本身是图片拼成的，没有文字层），"
            "请把对应页面另存为图片（JPG/PNG）后重新上传，走 OCR 识别。"
        )
    else:
        st.session_state["report_text"] = report_text
        with st.spinner("Agent 正在摘录异常指标、核查事实并比对用药安全..."):
            st.session_state["report_result"] = analyze_health_report(report_text, profile_id)
            st.session_state["report_profile_name"] = profile_name

if "report_text" in st.session_state:
    with st.expander("📄 查看提取的报告原文", expanded=False):
        st.text(st.session_state["report_text"])

if "report_result" in st.session_state:
    rep = st.session_state["report_result"]
    indicators = rep["indicators"]
    safety = rep["safety_result"]

    with st.expander("🧠 查看报告解读推理轨迹与 RAG 命中详情", expanded=False):
        for step in rep.get("execution_trace", []):
            st.markdown(f"- {step}")
        if rep.get("retrieved_guidelines"):
            st.markdown("**命中的用药安全规则条目：**")
            for g in rep["retrieved_guidelines"]:
                review_tag = "" if g.get("verified") else " ⚠️ 未经执业医生审核，仅作AI辅助参考"
                st.caption(f"• [{g['rule_id']}] {g['category']} (相关度: {g['score']}) — {g['citation']}{review_tag}")

    st.markdown(f"#### {st.session_state.get('report_profile_name', '')} 的体检报告解读")

    if indicators.abnormal_indicators:
        st.markdown("**⚠️ 异常指标摘录**")
        st.dataframe(
            [[i.item_name, i.reported_value, i.reference_range, i.deviation] for i in indicators.abnormal_indicators],
            column_config={"0": "指标", "1": "报告数值", "2": "参考范围", "3": "情况"},
            use_container_width=True
        )
    else:
        st.success("✅ 本次报告未摘录到明显异常指标（仍建议结合医生解读为准）。")

    if indicators.lifestyle_suggestions:
        for tip in indicators.lifestyle_suggestions:
            st.info(f"💡 **生活方式建议**：{tip}")

    if safety.risk_alerts:
        for alert in safety.risk_alerts:
            st.error(
                f"⚠️ **体检指标与用药潜在冲突：{alert.risk_title}**\n\n"
                f"{alert.detail}\n\n"
                f"📚 **参考依据**：`{alert.guideline_citation}`（AI 辅助提醒，非诊疗意见，建议与医生/药师确认）"
            )
    else:
        st.success("✅ 未发现本次异常指标与当前用药的已知冲突（仍建议以医生/药师意见为准）。")

    if safety.talking_points_for_doctor:
        with st.container(border=True):
            st.markdown("💬 **建议与医生沟通的要点**")
            for point in safety.talking_points_for_doctor:
                st.markdown(f"- {point}")

st.divider()
with st.expander("🗄️ 查看我的健康记录历史", expanded=False):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT entry_id, profile_id, profile_name, symptom_description, self_care_suggestions, safety_alerts, created_at
        FROM health_journal ORDER BY entry_id DESC
    """)
    records = cursor.fetchall()
    conn.close()

    if records:
        st.dataframe(
            records,
            column_config={
                "0": "记录ID",
                "1": "档案编号",
                "2": "姓名",
                "3": "症状描述",
                "4": "自我护理建议",
                "5": "触发提醒记录",
                "6": "记录时间"
            },
            use_container_width=True
        )

        st.markdown("##### 🗑️ 删除记录")
        record_options = {f"#{r[0]} - {r[2]} - {r[6]}": r[0] for r in records}
        col_del_select, col_del_btn = st.columns([3, 1])
        with col_del_select:
            record_to_delete_label = st.selectbox(
                "选择要删除的记录", list(record_options.keys()), label_visibility="collapsed"
            )
        with col_del_btn:
            if st.button("🗑️ 删除该记录", use_container_width=True):
                delete_journal_entry(record_options[record_to_delete_label])
                st.toast("🗑️ 记录已删除", icon="✅")
                st.rerun()
    else:
        st.caption("暂无已保存记录。")

with st.expander("🧬 开发者视图：待归纳的改进信号（agent 自迭代第一层）", expanded=False):
    st.caption(
        "自动记录事实核查失败、RAG 未命中但仍给出提醒、用户保存前手动修改等信号，"
        "供后续人工归纳为规则候选，不会自动写回用药安全规则库。"
    )
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT feedback_id, created_at, profile_id, feedback_type, source_node, detail, resolved
        FROM agent_feedback_log ORDER BY feedback_id DESC
    """)
    feedback_rows = cursor.fetchall()
    conn.close()

    if feedback_rows:
        st.dataframe(
            feedback_rows,
            column_config={
                "0": "ID",
                "1": "时间",
                "2": "档案编号",
                "3": "信号类型",
                "4": "来源节点",
                "5": "详情",
                "6": "已归纳"
            },
            use_container_width=True
        )
    else:
        st.caption("暂无记录。")

with st.expander("🧑‍⚕️ 规则候选审核（人工审批闸门）", expanded=False):
    st.caption(
        "点击下方按钮会让 LLM 归纳所有未处理的 rag_miss 反馈，草拟候选规则。"
        "草拟结果不会自动生效，必须人工点击「批准入库」才会写入用药安全规则库，且入库后依然标记为未经执业医生审核（verified=0）。"
    )
    if st.button("🔍 分析待处理反馈并生成规则候选", use_container_width=True):
        with st.spinner("正在归纳待处理的 rag_miss 反馈..."):
            batch = generate_guideline_candidates()
        if batch.candidates:
            st.toast(f"✅ 生成了 {len(batch.candidates)} 条候选规则，请在下方审核", icon="🧠")
        else:
            st.info("没有可归纳的新候选（暂无未处理的 rag_miss 反馈，或反馈过于个性化未被采纳）。")
        st.rerun()

    pending_candidates = get_pending_candidates()
    if pending_candidates:
        for row in pending_candidates:
            (candidate_id, created_at, category, trigger_keywords, guideline_content,
             safe_alternative, source_citation, rationale, source_feedback_ids) = row
            with st.container(border=True):
                st.markdown(f"**[{category}]**（候选ID {candidate_id}，{created_at}，来源反馈ID: {source_feedback_ids}）")
                st.markdown(f"- **触发关键词**：{trigger_keywords}")
                st.markdown(f"- **规则正文**：{guideline_content}")
                st.markdown(f"- **可参考替代方案**：{safe_alternative}")
                st.markdown(f"- **建议核实方向**：{source_citation} ⚠️ 尚未人工核实，仅为 AI 建议方向")
                st.caption(f"归纳理由：{rationale}")
                col_approve, col_reject = st.columns(2)
                with col_approve:
                    if st.button("✅ 批准入库", key=f"approve_{candidate_id}", use_container_width=True):
                        approve_candidate(candidate_id)
                        st.toast("✅ 已写入用药安全规则库（verified=0，仍需后续人工核实出处）", icon="📚")
                        st.rerun()
                with col_reject:
                    if st.button("❌ 驳回", key=f"reject_{candidate_id}", use_container_width=True):
                        reject_candidate(candidate_id)
                        st.toast("❌ 已驳回", icon="🗑️")
                        st.rerun()
    else:
        st.caption("暂无待审核的候选规则。")
