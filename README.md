# 企业知识库问答助手

<p align="center">
  <a href="https://github.com/kangpc/knowledge-base/stargazers"><img src="https://img.shields.io/github/stars/kangpc/knowledge-base?style=social" alt="GitHub Stars"></a>
  <a href="https://github.com/kangpc/knowledge-base/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.10+-green.svg" alt="Python">
  <img src="https://img.shields.io/badge/RAG-Hybrid%20Retrieval-orange" alt="RAG">
</p>

> 基于三阶段 RAG 流水线的企业文档问答系统：混合召回（语义 + BM25）→ Cross-Encoder 精排 → LLM 生成

![screenshot](assets/screenshot.png)

---

**如果这个项目对你有帮助，欢迎点个 ⭐ Star 支持一下！你的 Star 是我持续更新的动力 🙏**

---

---

## 架构概览

### RAG 流水线

```
用户提问
   │
   ▼
┌─────────────────────────────────────────────┐
│              阶段 1：混合召回（粗排）          │
│                                             │
│   语义检索（Chroma/Qwen3-Embedding-8B）      │
│            +                                │
│         BM25 关键词检索                      │
│            ↓                                │
│      RRF 融合排名  →  top-20 候选集           │
└─────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────┐
│         阶段 2：Cross-Encoder Rerank（精排） │
│    bge-reranker-v2-m3 逐对打分  →  top-4    │
└─────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────┐
│           阶段 3：LLM 生成（DeepSeek）       │
│   top-4 chunks → Prompt → 结构化回答         │
└─────────────────────────────────────────────┘
   │
   ▼
答案 + 引用来源（文档名 · 页码 · 原文预览）+ 耗时
```

### 类图

```mermaid
classDiagram
    class KnowledgeBaseEngine {
        +persist_dir: str
        +embeddings: OpenAIEmbeddings
        +llm: ChatOpenAI
        +vectorstore: Chroma
        +hybrid_retriever: HybridRetriever
        +cross_encoder: CrossEncoder
        +ask(question) dict
        +add_pdf(pdf_path, source_name) int
        +list_documents() list
        -_retrieve_and_rerank_docs(query, top_k) tuple
        -_load_chunks_from_store() list
    }

    class HybridRetriever {
        +chunks: list
        +bm25: BM25Retriever
        +vectorstore: Chroma
        +retrieve_wide(query, k) list
        +rebuild_bm25(chunks)
    }

    class BM25Retriever {
        +chunks: list
        +bm25: BM25Okapi
        +retrieve(query, k) list
        -_tokenize(text) list
    }

    class Chroma {
        +similarity_search(query, k) list
        +add_documents(docs)
        +get() dict
    }

    KnowledgeBaseEngine *-- HybridRetriever : 持有
    KnowledgeBaseEngine *-- Chroma : 持有
    HybridRetriever *-- BM25Retriever : 持有
    HybridRetriever --> Chroma : 语义检索
```

---

## 技术栈

| 层次 | 技术 | 说明 |
|------|------|------|
| 前端 | Streamlit | 聊天界面 + PDF 上传 |
| 向量存储 | ChromaDB | 持久化向量索引 |
| Embedding | Qwen3-Embedding-8B | ModelScope API |
| 关键词检索 | BM25 (rank-bm25) | 专有名词精确匹配 |
| 排名融合 | RRF | 融合语义与关键词排名 |
| 精排模型 | BAAI/bge-reranker-v2-m3 | Cross-Encoder，本地运行 |
| LLM | DeepSeek Chat | 生成最终回答 |
| PDF 解析 | pdfplumber | 比 PyPDF 文字质量更好 |

---

## 快速启动

### 1. 安装依赖

```bash
conda activate ai-auto   # 或你的 Python 环境
pip install -r requirements.txt
```

### 2. 配置环境变量

新建 `.env`：

```env
MODELSCOPE_API_KEY=your_modelscope_key
DEEPSEEK_API_KEY=your_deepseek_key
EMBED_MODEL=Qwen/Qwen3-Embedding-8B
LLM_MODEL=deepseek-chat
```

### 3. 配置本地 Rerank 模型

代码中 `RERANKER_MODEL` 指向本地模型路径，默认：

```
/Users/kpc/workspace/model/BAAI/bge-reranker-v2-m3
```

如需修改，在 `rag_core.py` 第 35 行调整路径，或从 [HuggingFace](https://huggingface.co/BAAI/bge-reranker-v2-m3) / ModelScope 下载。

### 4. 启动

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501`

---

## 功能说明

**侧边栏**
- 展示已索引文档列表
- 上传 PDF（支持多文件） → 自动解析 → 切块 → 向量化入库
- 智能去重：已索引文档直接跳过；源文件丢失时重新上传可补存原文

**问答区**
- 聊天式多轮交互
- 每条回答展示引用来源（文档名 · 页码 · 原文片段）
- 显示检索总耗时（ms）
- 无相关内容时明确回答「未找到相关内容」，不编造

---

## 目录结构

```
knowledge-base/
├── app.py              # Streamlit 前端与交互逻辑
├── rag_core.py         # RAG 引擎（召回 / 精排 / 生成）
├── requirements.txt    # Python 依赖
├── .env                # API Keys（不入 git）
├── assets/             # 文档截图等静态资源
├── uploads/            # 上传 PDF 的本地备份
└── chroma_db/          # ChromaDB 向量库（不入 git）
```

---

## RAG 流水线详解

### 阶段 1：混合召回

同一个问题走两路检索：

- **语义检索**：Qwen3-Embedding-8B 将问题和文档编码为向量，余弦相似度匹配（擅长理解近义表达，如「安装」≈「部署」）
- **BM25 检索**：基于词频逆文档频率的关键词精确匹配（擅长专有名词，如「bge-reranker-v2-m3」）

两路各取 top-60，通过 **RRF（Reciprocal Rank Fusion）** 融合排名，输出 top-20 候选集。RRF 公式：

$$\text{score}(d) = \sum_{r \in R} \frac{1}{k + r(d)}, \quad k=60$$

### 阶段 2：Cross-Encoder Rerank

将问题与每个候选 chunk 拼接后送入 `bge-reranker-v2-m3` 精细打分，取 top-4。

相比 Embedding 的「编码→比较」，Cross-Encoder 直接处理问题+文档的完整上下文，精度更高，但计算量大，只适合对候选集做精排。

### 阶段 3：LLM 生成

top-4 chunks 注入 Prompt，约束 LLM：
- 只基于提供的文档回答
- 找不到相关内容直接说明，不编造
- 回答控制在 200 字以内

---

## Contributing

欢迎 PR 和 Issue！如果你有好的想法或发现了问题，请随时提出。

1. Fork 本仓库
2. 创建你的 feature 分支（`git checkout -b feature/amazing-feature`）
3. 提交改动（`git commit -m 'Add some amazing feature'`）
4. 推送到分支（`git push origin feature/amazing-feature`）
5. 开一个 Pull Request

---

## License

本项目基于 [MIT License](LICENSE) 开源，你可以自由使用、修改和分发。

---

<p align="center">
如果这个项目对你有帮助，请给个 ⭐ Star 支持一下！<br>
<a href="https://github.com/kangpc/knowledge-base/stargazers">⭐ Star on GitHub</a>
</p>
