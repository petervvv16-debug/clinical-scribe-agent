# 💊 AI 个人健康与用药安全助手

基于 LangGraph 的循环反思状态机 + 本地用药安全规则 RAG 溯源提醒。仅用于个人健康记录整理与潜在用药冲突提醒，**不提供医学诊断，也不开具处方**。

## 环境准备

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 填入自己的 MODEL_PROVIDER / API Key
```

## 启动方式

**本地原生窗口（推荐）**：

```bash
python launcher.py
```

会在后台拉起 Streamlit 服务并弹出一个独立的原生窗口，无需手动打开浏览器。

**开发调试（浏览器）**：

```bash
streamlit run app.py
```

首次运行会自动初始化 `clinic.db`（本地 SQLite，已在 `.gitignore` 中排除，不会提交到仓库）。

## 数据来源说明

`data/icd10_full.csv` 来自第三方整理的开源语料（无 LICENSE），仅用于本地开发检索，若需公开分发或商用，请先确认授权，详见 `data/README.md`。
