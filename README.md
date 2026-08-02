# 📚 YannickVault —— 本地智能知识库

把散落的 PDF / Word / Markdown / TXT / PPT / Excel 变成可**自然语言检索与溯源**的第二大脑。
本地优先、隐私可控；Embedding / Rerank / LLM 全部 Provider 可插拔。

## 功能

- **多格式摄入**：PDF、MD、TXT、DOCX、PPTX、XLSX；扫描件可选 OCR（需系统 Tesseract）
- **智能切分**：Markdown/Word 标题层级 → 段落 → 语义窗口，**父子块**（小块检索、大块喂 LLM）
- **混合检索**：向量（语义）+ BM25（关键词）→ RRF 融合 → 可插拔重排（Jina / Cohere / 本地）
- **RAG 问答**：引用溯源、双保险拒答、流式输出、查询改写反思、多轮会话
- **Agent 模式（默认开启）**：ReAct 式工具编排，多轮工具调用、意图分流（检索 / 管理 / 工具 / 闲聊 / 澄清），LLM 不支持 function calling 时自动降级为经典 RAG
- **工具清单（10 个，三级权限）**：read 只读（检索 / 列文档 / 摘要 / 对比 / 统计 / 计算 / 时间）、web 联网搜索（默认关闭）、write（生成笔记 / 删除文档，破坏性操作需确认）
- **联网兜底**：知识库拒答后可选 DuckDuckGo 搜索（**默认关闭**，UI 显式开启）
- **稳定可靠**：MD5 去重、增量索引、断点续传、SQLite 单一事实源（SSOT），向量库坏了 `rebuild_index.py` 一键重建
- **质量可评测**：金标集 + Recall/MRR/NDCG 一键评测，阈值自动标定

## 安装

```bash
cd yannick_vault
pip install -r requirements.txt
```

Python 3.10+（已在 3.12 验证）。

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

# 更换 Embedding 模型后重建索引（必须）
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

## 金标评测

编辑 `evals/golden_set.json`，为你的文档准备 `positive`（含 `source_files`）与 `negative` 问题：

```json
{
  "positive": [
    {"question": "文档里关于某主题怎么说？", "expected_answer": "...", "source_files": ["某文档.pdf"]}
  ],
  "negative": ["这个知识库里绝不可能出现的问题？"]
}
```

然后运行 `python scripts/eval.py` 得到 Recall@5 / Recall@10 / MRR / NDCG@10 与负例拒答率，并自动对比上次结果防止回归。

## 目录结构

```
yannick_vault/
├── app.py                  # Streamlit 主入口（5 页）
├── config.py               # 配置（.env + settings.yaml）
├── settings.yaml           # Provider / 阈值 / 开关
├── core/                   # loader / splitter / db / indexer /
│                           # ingest / retriever / qa_engine / chat / agent
│                           # agent_loop.py（ReAct 编排）+ tools/（kb / util 工具）
├── providers/              # embedding / rerank / llm（可插拔）
├── storage/                # raw/ 原始副本 + chroma_db/ 向量（可重建）
│                           # + notes/（Agent 生成笔记落盘）
├── data/                   # yannick_vault.db（SQLite 事实源）
├── scripts/                # import_dir / rebuild_index / calibrate / eval / watch
├── evals/golden_set.json   # 金标集
└── tests/                  # 单元 + 集成测试
```

## 常见问题

- **嵌入/LLM 报错**：确认 `.env` 里 Key 已填，或到「设置」页切到 Ollama / 本地模式。
- **更换 Embedding 模型（维度变化）**：先改 `settings.yaml` 再跑 `python scripts/rebuild_index.py`，启动日志也会提示。
- **检索不准**：到「设置」页调大查询改写阈值；编辑 `userdict.txt` 加入专名；开启 Jina/Cohere 重排。
- **拒答误报**：用 `python scripts/calibrate.py` 按你的金标集重新标定阈值。
- **Agent 模式对 LLM 的要求**：需要支持 function calling 的模型（如 DeepSeek / OpenAI / Qwen2.5 等）；若模型不支持，会自动降级为经典 RAG 模式。
- **删除文档 / 生成笔记**：属于写入类工具，执行前会弹出确认；`kb_admin` 删除为破坏性操作，务必核对文档名后再确认。
