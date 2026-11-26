# 💊 AI 个人健康与用药安全助手 (Clinical Scribe Agent)

基于 **LangGraph 循环反思状态机** 与 **本地混合 RAG 规则溯源** 的个人健康记录与用药安全提醒工具。

> ⚠️ **免责声明**：本工具仅用于个人健康记录整理与潜在用药冲突提醒，**不提供医学诊断，也不开具处方**。所有提醒均为 AI 基于本地规则与公开资料自动生成，仅供参考；如有不适或用药疑问，请及时咨询执业医师或药师。

---

## 核心特性

1. **LangGraph 反思闭环工作流**（`agent_core.py`）
   - `retrieve_context` → `extract_symptom_log` → `fact_verify`（防幻觉与数值遗漏自检，未通过自动打回重写，最多重试 2 次）→ `safety_check`（结合个人档案与安全规则排查冲突）→ `generate_advisory`（生成给医生/药师的沟通要点）。
2. **个人/家庭健康档案实时编辑**（`app.py`）
   - 支持多家庭成员切换；`过敏史`、`既往慢病`、`当前用药` 支持直接在页面实时修改并自动持久化到 SQLite（`clinic.db`），后续分析立即生效。
3. **本地混合 RAG 检索**（`rag_engine.py`）
   - 基于 `TfidfVectorizer`（字符 n-gram 余弦相似度）+ 关键词命中加权，从本地 `clinic.db` 检索 `icd10_dict`（术语转述参考）与 `clinical_guidelines`（用药安全规则）。
4. **多模态输入**
   - **本地语音转写**（`asr_engine.py`）：基于 `faster-whisper`（`small` 模型，首次使用会自动下载模型权重到本地缓存）。
   - **体检报告解读**（`report_engine.py` + `agent_core.py`）：支持文字型 PDF（`pdfplumber`）及扫描件/图片（`pytesseract` OCR），提取异常指标并交叉核查当前用药冲突。
5. **反馈日志与规则候选自进化**（`feedback_log.py` / `guideline_curator.py`）
   - 自动记录事实核查失败（`fact_check_fail`）及未命中本地规则库的安全提醒（`rag_miss`），支持归纳生成待人工审核的规则候选（`guideline_candidates`），审核通过后才写入规则库。

---

## 项目结构

```text
.
├── app.py                   # Streamlit 主界面（档案实时编辑、语音/文本/报告输入、日志与规则审核）
├── agent_core.py            # LangGraph 状态机与体检报告解读核心逻辑
├── rag_engine.py            # 本地 TF-IDF + 关键词混合 RAG 检索引擎
├── db_init.py               # clinic.db 初始化（预设档案、ICD-10 字典、用药安全规则）
├── asr_engine.py            # Faster-Whisper 本地语音转写
├── report_engine.py         # PDF / 图片 OCR 体检报告文本提取
├── feedback_log.py          # 反思失败与 RAG 未命中反馈日志
├── guideline_curator.py     # 基于反馈日志归纳待审核规则候选
├── launcher.py              # PyWebView 原生桌面窗口启动器
├── test_agent.py            # 端到端冒烟脚本（需配置真实 API Key）
├── eval_benchmark.py        # 基准评测脚本（需配置真实 API Key）
├── tests/                   # 离线单元测试（无需 API Key）
├── data/                    # ICD-10 本地词典数据及来源说明
└── scripts/                 # macOS 启动辅助脚本
```

---

## 环境准备

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 填入自己的 MODEL_PROVIDER (deepseek/anthropic) 与 API Key
```

### 可选系统依赖（图片 OCR）

体检报告上传功能支持图片（JPG/PNG）OCR 识别，如需使用需额外安装系统级 Tesseract OCR 引擎（含中文语言包）：

```bash
brew install tesseract tesseract-lang
```

PDF 体检报告若本身带文字层（绝大多数医院系统导出的 PDF 都是），无需 Tesseract 即可直接解析；只有上传扫描件图片时才会用到 OCR。

---

## 启动方式

**本地原生窗口（推荐）**：

```bash
python launcher.py
```

会在后台拉起 Streamlit 服务并弹出独立的原生窗口，无需手动打开浏览器。

**开发调试（浏览器）**：

```bash
streamlit run app.py
```

首次运行会自动初始化 `clinic.db`（本地 SQLite，已在 `.gitignore` 中排除，不会提交到仓库）。

---

## 运行测试

**离线单元测试**（无需配置 LLM API Key，验证数据库初始化、RAG 检索、规则溯源校验、反馈日志）：

```bash
python -m unittest discover -s tests -v
```

**端到端 Agent 测试 / 基准评测**（需在 `.env` 中配置有效 API Key）：

```bash
python test_agent.py
python eval_benchmark.py
```

---

## 数据来源与开源协议

- 代码部分采用 [MIT License](LICENSE)。
- `data/icd10_full.csv` 来自第三方整理的开源语料（无 LICENSE），仅用于本地开发检索；若需公开分发或商用，请先确认授权，详见 [data/README.md](data/README.md)。
