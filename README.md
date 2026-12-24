# 📚 YannickVault —— 本地智能知识库

把散落的 PDF / Word / Markdown / TXT / PPT / Excel 变成可**自然语言检索与溯源**的第二大脑。
本地优先、隐私可控；Embedding / Rerank / LLM 全部 Provider 可插拔。

## 功能

- **多格式摄入**：PDF、MD、TXT、DOCX、PPTX、XLSX；扫描件可选 OCR（需系统 Tesseract）
- **智能切分**：Markdown/Word 标题层级 → **按章节**切分 → 段落 → 语义窗口，**父子块**
  （只有叶子块进向量库与 BM25，父块只存在 SQLite 里供检索时展开上下文）
- **混合检索**：向量（语义）+ BM25（关键词）→ RRF 融合 → 可插拔重排（Jina / Cohere / 硅基流动 / 本地）
- **RAG 问答**：引用溯源、双保险拒答、流式输出、查询改写反思、多轮会话
- **Agent 模式（默认开启）**：ReAct 式工具编排，多轮工具调用、意图分流（检索 / 管理 / 工具 / 闲聊 / 澄清），LLM 不支持 function calling 时自动降级为经典 RAG
- **工具清单（10 个，三级权限）**：read 只读（检索 / 列文档 / 摘要 / 对比 / 统计 / 计算 / 时间）、web 联网搜索（默认关闭）、write（生成笔记 / 删除文档，破坏性操作需确认）
- **联网兜底**：知识库拒答后可选 DuckDuckGo 搜索（**默认关闭**，UI 显式开启）
- **稳定可靠**：MD5 去重（并发安全）、增量索引、断点续传、SQLite 单一事实源（SSOT），
  向量库坏了可**直接从 SQLite 重建**（不依赖源文件是否还在）
- **质量可评测**：金标集 + Recall/MRR/NDCG 一键评测，标定/评测**留出集分离**，阈值自动标定

## 安装

```bash
cd yannick_vault
python -m venv .venv && .venv\Scripts\activate    # Windows；强烈建议用虚拟环境
pip install -r requirements.txt
```

Python 3.10+（已在 3.12 验证）。

> **依赖提示**：`streamlit 1.60` 需要 `starlette>=0.46`（否则 `import streamlit` 会因
> `DEFAULT_EXCLUDED_CONTENT_TYPES` 直接崩），而部分旧版 `fastapi` 又把 starlette 钉在 `<0.42`。
> `requirements.txt` 已显式声明 `starlette>=0.46,<0.50`；若你在共享环境里同时用 fastapi，
> 请一并升级到 `fastapi>=0.141`（`pip install -U "fastapi>=0.141"`），或用独立虚拟环境。
> OCR 是可选的，见 `requirements.txt` 末尾注释（需要系统 Tesseract）。

## 配置

```bash
cp .env.example .env        # 填入 API Key
```

| 环境变量 | 用途 |
| :--- | :--- |
| `SILICONFLOW_API_KEY` | 硅基流动嵌入（BAAI/bge-m3，中文首选） |
| `OPENAI_API_KEY` | OpenAI 嵌入（text-embedding-3-small） |
| `JINA_API_KEY` / `COHERE_API_KEY` | 重排 |
| `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` | LLM（DeepSeek/OpenAI/硅基流动等 OpenAI 兼容） |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | 本地 Ollama（完全离线） |

Provider 选择与所有阈值都在 `settings.yaml`（或 UI「设置」页）切换。

## 运行

```bash
streamlit run app.py
```

浏览器打开后共 5 个页面：**导入** · **对话** · **知识库** · **设置** · **统计**。

「对话」页顶部有 **🤖 Agent 模式** 开关（默认开启）：开启后模型可自主调用工具，回答时实时显示工具调用轨迹与引用；关闭则回到经典 RAG。工具权限相关配置见 `settings.yaml` 的 `agent:` 段（轮数上限、意图分流、澄清等）。

```bash
# 命令行目录导入
python scripts/import_dir.py D:\docs

# 更换 Embedding 模型后重建索引（必须）—— 直接从 SQLite 重建，源文件不在也能恢复
python scripts/rebuild_index.py

# 一键评测（与上次结果 diff）
python scripts/eval.py

# 拒答阈值自动标定
python scripts/calibrate.py

# 目录监听（可选，自动增量索引）
python scripts/watch.py D:\docs

# 单元 + 集成测试
python -m pytest tests -q
```

## 行为约定（重要）

这些行为都经过测试固化（`tests/unit/test_audit_regressions.py`），改动前请先看对应测试：

| 行为 | 说明 |
| :--- | :--- |
| **只有叶子块参与检索** | 向量库/BM25 里没有父块；父块仅用于把完整上下文喂给 LLM。命中项一定能向上展开父块 |
| **拒答是双保险** | ① Top-1 余弦低于 `refusal.absolute_threshold` 且与 Top-2 分差小于 `margin` → 拒答；② 知识问答意图下模型**一次检索都没调用**就作答 → 拒答（`agent.require_kb_grounding: false` 可关闭）。检索到低置信内容是拒答依据，但**某一次子查询没结果不算**——其它查询命中了就正常回答 |
| **引用编号全局一致** | 工具返回给模型的 `[n]` 与界面展示的引用编号来自同一张登记表，同一块不会占两个编号（多次检索也不会错位） |
| **破坏性操作三重防护** | ① UI 上有「✅ 确认执行 / ❌ 取消」按钮；② 文本确认必须"整句就是在确认"（带疑问、列举语气的消息一律不算）；③ 用户中间聊了别的，挂起操作立即失效 |
| **删文档不留半条内容** | 删除正本时，同内容的 `duplicate` 副本会被自动恢复并重新索引（否则内容会凭空消失） |
| **非 indexed 文档不可检索** | 失败 / 重复 / 重导中途的文档，即使残留向量也不会被召回（没有幽灵内容） |
| **重建索引走 SSOT** | `rebuild_index.py` / UI 重建都用 SQLite 里的块重新嵌入，不重新解析源文件 |
| **页码可溯源** | PDF 页号 / PPTX 幻灯片号会一路带到块与引用（「第X页」不再恒为"无页码"） |
| **子查询调用次数有上限** | `search_kb` 的 `top_k` 被夹紧到 1~20；轮数用尽时会**再补一次无工具的收尾生成**，把已取回的工具结果综合成回答，而不是只回一句"未能完成" |

## 金标评测

编辑 `evals/golden_set.json`，为你的文档准备 `positive`（含 `source_files`）与 `negative` 问题。
推荐**拆成标定段与留出段**：用同一批样本既标定阈值又评测指标，得到的是训练集指标，会过拟合。

```json
{
  "calibrate": {
    "positive": [
      {"question": "文档里关于某主题怎么说？", "expected_answer": "...", "source_files": ["某文档.pdf"]}
    ],
    "negative": ["这个知识库里绝不可能出现的问题？"]
  },
  "holdout": {
    "positive": [{"question": "另一批留出问题？", "expected_answer": "...", "source_files": ["某文档.pdf"]}],
    "negative": ["另一个不可能的负例？"]
  }
}
```

（没有 `calibrate` / `holdout` 两段时，会退回读取顶层的 `positive` / `negative` 并提示你拆分。）

- `python scripts/eval.py` —— Recall@5 / Recall@10 / MRR / NDCG@10 与负例拒答率，自动与上次结果 diff。
  **自带自检**：正例太少（默认 < 5）或检测到"示例/占位"内容时直接退出码 1、不写报告，避免输出假指标。
- `python scripts/calibrate.py` —— 用真实 Top-1/Top-2 分差在网格上标定 `absolute_threshold` 与 `margin`；
  若 margin 维度退化（所有取值等价、或样本都没有分差），会**报错而不是静默取网格上界**。

## 目录结构

```
yannick_vault/
├── app.py                  # Streamlit 主入口（5 页）
├── config.py               # 配置（.env + settings.yaml，含类型校验与 reload）
├── settings.yaml           # Provider / 阈值 / 开关
├── core/                   # loader / splitter / db / indexer /
│                           # ingest / retriever / qa_engine / chat / agent
│                           # agent_loop.py（ReAct 编排）+ tools/（kb / util 工具）
├── providers/              # embedding / rerank / llm（可插拔）
├── storage/                # raw/ 原始副本 + chroma_db/ 向量（可重建）
│                           # + notes/（Agent 生成笔记落盘）
├── data/                   # yannick_vault.db（SQLite 事实源）
├── scripts/                # import_dir / rebuild_index / calibrate / eval / watch
├── evals/golden_set.json   # 金标集（calibrate / holdout 两段）
└── tests/                  # 单元 + 集成测试（含 test_audit_regressions.py 回归集）
```

## 常见问题

- **嵌入/LLM 报错**：确认 `.env` 里 Key 已填且有效（401 表示 Key 无效/过期），或到「设置」页切到 Ollama / 本地模式。
- **`import streamlit` 直接崩**：`starlette` 版本过低，见上方「安装」里的依赖提示。
- **更换 Embedding 模型（维度变化）**：先改 `settings.yaml` 再跑 `python scripts/rebuild_index.py`，启动日志也会提示。
- **检索不准**：到「设置」页调大查询改写阈值；编辑 `userdict.txt` 加入专名；开启 Jina / Cohere / 硅基流动重排。
- **拒答误报**：用 `python scripts/calibrate.py` 按你的金标集重新标定阈值；确认负例集里没有"其实知识库里有"的问题。
- **Agent 模式对 LLM 的要求**：需要支持 function calling 的模型（如 DeepSeek / OpenAI / Qwen2.5 等）。
  注意 `supports_tools` 由 Provider 能力声明决定（内置 `api` / `ollama` 均声明为支持），
  若你用的模型实际上不支持工具调用，请关掉「Agent 模式」开关，否则会因"没调用检索"而被拒答。
- **删除文档 / 生成笔记**：属于写入类工具，执行前会弹出确认；删除是破坏性操作，
  推荐直接用对话页弹出确认区的「✅ 确认执行」按钮，并核对目标文档名后再确认。
- **导入后失败明细为空**：明细现在跨批次累积（以前只显示最后一批）。
