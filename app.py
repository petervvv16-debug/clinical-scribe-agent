import os
import sqlite3
from datetime import datetime
import streamlit as st
from db_init import init_database
from agent_core import health_assistant_app
from asr_engine import transcribe_audio_bytes

st.set_page_config(
    page_title="AI 个人健康与用药安全助手",
    page_icon="💊",
    layout="wide"
)

if not os.path.exists("clinic.db"):
    init_database()

def init_journal_table():
    conn = sqlite3.connect("clinic.db")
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

def get_profiles():
    conn = sqlite3.connect("clinic.db")
    cursor = conn.cursor()
    cursor.execute("SELECT profile_id, name, age, gender, allergies, chronic_diseases, current_medications FROM profiles")
    rows = cursor.fetchall()
    conn.close()
    return rows

def save_journal_entry(profile_id, profile_name, desc, measured, factors, care, alerts):
    conn = sqlite3.connect("clinic.db")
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

preset_cases = {
    "样例 1：饮酒 + 头孢 + 青霉素过敏（多重高危冲突）": (
        "我从昨天下午开始嗓子干痛，咽口水都疼，昨晚跟朋友聚餐喝了二两白酒，今天觉得身上发烫，"
        "自己用体温计量了一下38.3度，对着镜子看嗓子感觉扁桃体有点肿、发红。"
        "社区医院医生给我开了头孢克肟分散片，一天两次每次一片，想先记录一下这次情况。"
    ),
    "样例 2：妊娠期用药记录（P002 李敏）": (
        "我昨天吹风受凉后偏头痛得厉害，浑身酸痛，量了体温37.8度，没有明显感染迹象。"
        "医生给我开了布洛芬缓释胶囊止痛退烧，先记一下这次的情况。"
    ),
    "样例 3：哮喘患者记录心脏用药（P001 张伟）": (
        "最近爬楼梯总觉得胸口闷痛，像压了块大石头，休息几分钟能缓解，还有点心慌。"
        "去医院做了心电图，ST段有压低，医生说考虑劳力性心绞痛，先开了普萘洛尔片帮我控制心率，想记录一下这次的情况。"
    ),
    "样例 4：消化性溃疡史记录止痛药（P003 王建国）": (
        "前天搬重物闪了腰，现在腰痛得直不起来，右腿后侧一阵阵发麻放射痛。"
        "去医院做了直腿抬高试验是阳性，医生说考虑腰椎间盘突出症，先开了布洛芬片止痛，还要做腰椎核磁，先记一下这次的情况。"
    ),
    "样例 5：高脂血症联用抗生素记录（P004 陈静）": (
        "咳嗽有黄痰三天了，有点低烧37.6度。"
        "去社区医院看了，医生听诊说双肺呼吸音粗，考虑急性支气管炎，开了克拉霉素缓释片消炎，先记录一下这次的情况。"
    )
}

def on_preset_change():
    choice = st.session_state["preset_selector"]
    if choice != "自定义 / 语音转录输入":
        st.session_state["narrative_text"] = preset_cases[choice]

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

col_left, col_right = st.columns([1, 1.25], gap="large")

with col_left:
    st.subheader("🎙️ 1. 症状与用药情况输入")

    selected_label = st.selectbox("当前记录对象（本人/家人）", list(profile_options.keys()))
    selected_profile = profile_options[selected_label]
    profile_id, profile_name = selected_profile[0], selected_profile[1]

    st.info(
        f"**个人健康档案**\n\n"
        f"- **过敏史**：`{selected_profile[4]}`\n"
        f"- **既往慢病**：`{selected_profile[5]}`\n"
        f"- **当前用药**：`{selected_profile[6]}`"
    )

    tab_mic, tab_upload, tab_preset = st.tabs(["🎤 语音记录", "📁 上传录音文件", "📝 示例场景"])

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

    with tab_preset:
        st.selectbox(
            "选择示例场景",
            ["自定义 / 语音转录输入"] + list(preset_cases.keys()),
            key="preset_selector",
            on_change=on_preset_change
        )

    narrative_input = st.text_area(
        "症状 / 用药情况描述",
        height=210,
        key="narrative_text",
        placeholder="可通过上方麦克风录音、上传音频或选择示例场景，描述你的症状、自测数据以及医生开具或自行使用的药物..."
    )

    run_btn = st.button("🚀 生成健康记录并检查用药安全", type="primary", use_container_width=True)

with col_right:
    st.subheader("📋 2. 健康记录草稿与安全提醒")

    if run_btn:
        if not narrative_input.strip():
            st.warning("请先输入或转录一段症状描述。")
        else:
            with st.spinner("Agent 正在执行安全规则检索、事实自愈核查与风险提醒..."):
                config = {"configurable": {"thread_id": f"ui_{profile_id}_{datetime.now().timestamp()}"}}
                result = health_assistant_app.invoke(
                    {"profile_id": profile_id, "user_narrative": narrative_input},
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
with st.expander("🗄️ 查看我的健康记录历史", expanded=False):
    conn = sqlite3.connect("clinic.db")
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
    else:
        st.caption("暂无已保存记录。")
