"""
企业知识库问答系统 - RAG 核心引擎

流水线：
  阶段1 混合召回（粗排）：语义检索 + BM25 关键词检索，RRF 融合 → 候选集 top-20
  阶段2 Rerank（精排）  ：Cross-Encoder（bge-reranker-v2-m3）对候选集逐一打分 → top-4
  阶段3 生成            ：top-4 chunks → LLM 生成答案

KnowledgeBaseEngine 封装了上述流水线，并支持运行时追加新 PDF 文档。
"""

import logging
import os
import shutil
import time
import pdfplumber
from dotenv import load_dotenv

# pdfminer 的 FontBBox 警告不影响文本提取，直接过滤掉
logging.getLogger("pdfminer").setLevel(logging.ERROR)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
RERANKER_MODEL = "/Users/kpc/workspace/model/BAAI/bge-reranker-v2-m3"


def load_pdf_pages(pdf_path: str) -> list[Document]:
    """用 pdfplumber 加载 PDF，保留 page 元数据，文字质量优于 PyPDFLoader"""
    docs = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text(x_tolerance=1, y_tolerance=3) or ""
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"page": i, "source": pdf_path},
                ))
    return docs


def get_embeddings():
    return OpenAIEmbeddings(
        model=os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-8B"),
        api_key=os.getenv("MODELSCOPE_API_KEY"),
        base_url="https://api-inference.modelscope.cn/v1",
        check_embedding_ctx_length=False,
        chunk_size=50,
    )


def get_llm():
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com/v1",
        temperature=0,
    )


class BM25Retriever:
    def __init__(self, chunks: list[Document]):
        self.chunks = chunks
        tokenized = [self._tokenize(doc.page_content) for doc in chunks]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    def _tokenize(self, text: str) -> list[str]:
        tokens = []
        for word in text.split():
            if all('一' <= c <= '鿿' for c in word):
                tokens.extend(list(word))
            else:
                tokens.append(word.lower())
        return tokens if tokens else [text]

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(self._tokenize(query))
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i] for i in top_idx]


class HybridRetriever:
    """语义检索 + BM25 + RRF 融合的混合召回器"""

    def __init__(self, chunks: list[Document], vectorstore: Chroma):
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks)
        self.vectorstore = vectorstore

    def rebuild_bm25(self, chunks: list[Document]):
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks)

    def retrieve_wide(self, query: str, k: int = 20) -> list[Document]:
        n = k * 3  # 宽召回，给 RRF 足够的融合空间

        semantic_docs = self.vectorstore.similarity_search(query, k=n)
        bm25_docs = self.bm25.retrieve(query, k=n)

        semantic_rank = {doc.page_content[:80]: i for i, doc in enumerate(semantic_docs)}
        bm25_rank = {doc.page_content[:80]: i for i, doc in enumerate(bm25_docs)}

        all_docs: dict[str, Document] = {}
        for doc in semantic_docs + bm25_docs:
            key = doc.page_content[:80]
            if key not in all_docs:
                all_docs[key] = doc

        K = 60

        def rrf_score(key: str) -> float:
            score = 0.0
            if key in semantic_rank:
                score += 1.0 / (K + semantic_rank[key])
            if key in bm25_rank:
                score += 1.0 / (K + bm25_rank[key])
            return score

        ranked_keys = sorted(all_docs.keys(), key=rrf_score, reverse=True)
        return [all_docs[key] for key in ranked_keys[:k]]


PROMPT = ChatPromptTemplate.from_template("""
你是企业知识库助手，只根据以下文档内容回答问题。
如果文档中无相关内容，直接说"未找到相关内容"，不要编造。
回答控制在200字以内。

文档：
{context}

问题：{question}
回答：""")


def _get_source_name(meta: dict) -> str:
    """从 metadata 中提取文档名：优先 source_name，其次取 source 路径的文件名"""
    if meta.get("source_name"):
        return meta["source_name"]
    raw = meta.get("source", "")
    return os.path.basename(raw) if raw else "未知文档"


def format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(
        f"[来源：{_get_source_name(d.metadata)} 第{d.metadata.get('page', 0) + 1}页] {d.page_content}"
        for d in docs
    )


class KnowledgeBaseEngine:
    """企业知识库问答引擎：混合召回 + Cross-Encoder Rerank + LLM 生成"""

    def __init__(self, persist_dir: str = CHROMA_DIR):
        self.persist_dir = persist_dir
        self.embeddings = get_embeddings()
        self.llm = get_llm()

        self.vectorstore = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embeddings,
        )

        chunks = self._load_chunks_from_store()
        self.hybrid_retriever = HybridRetriever(chunks, self.vectorstore)

        self.cross_encoder = CrossEncoder(RERANKER_MODEL)

        self.chain = (
            {
                "context": self._retrieve_and_rerank,
                "question": RunnablePassthrough(),
            }
            | PROMPT | self.llm | StrOutputParser()
        )

    # ── 内部辅助 ──────────────────────────

    def _load_chunks_from_store(self) -> list[Document]:
        data = self.vectorstore.get()
        return [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(data["documents"], data["metadatas"])
        ]

    def _retrieve_and_rerank(self, query: str, top_k: int = 4) -> str:
        docs, _ = self._retrieve_and_rerank_docs(query, top_k=top_k)
        return format_docs(docs)

    def _retrieve_and_rerank_docs(self, query: str, top_k: int = 4):
        candidates = self.hybrid_retriever.retrieve_wide(query, k=20)
        if not candidates:
            return [], []
        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.cross_encoder.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        top_docs = [doc for doc, _ in ranked[:top_k]]
        return top_docs, ranked[:top_k]

    # ── 对外接口 ──────────────────────────

    def ask(self, question: str) -> dict:
        """问答：返回 answer / sources / latency_ms"""
        t0 = time.time()
        answer = self.chain.invoke(question)
        top_docs, _ = self._retrieve_and_rerank_docs(question)
        latency_ms = (time.time() - t0) * 1000

        sources = [
            {
                "source_name": d.metadata.get("source_name", "未知文档"),
                "page": d.metadata.get("page", 0) + 1,
                "preview": d.page_content[:100].strip(),
            }
            for d in top_docs
        ]
        return {"answer": answer, "sources": sources, "latency_ms": round(latency_ms, 1)}

    def add_pdf(self, pdf_path: str, source_name: str | None = None) -> int:
        """加载 PDF，切块、向量化并追加到知识库，返回新增 chunk 数"""
        source_name = source_name or os.path.basename(pdf_path)

        pages = load_pdf_pages(pdf_path)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=512,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "，", " ", ""],
        )
        docs = splitter.split_documents(pages)
        for doc in docs:
            doc.metadata["source_name"] = source_name

        self.vectorstore.add_documents(docs)

        # 重建 BM25 索引（混合召回需要全量 chunk）
        chunks = self._load_chunks_from_store()
        self.hybrid_retriever.rebuild_bm25(chunks)

        return len(docs)

    def list_documents(self) -> list[str]:
        """列出知识库中已索引的文档名"""
        data = self.vectorstore.get()
        names = {_get_source_name(meta) for meta in data["metadatas"]}
        return sorted(names)


def reset_knowledge_base():
    """删除向量库目录（仅用于重新初始化）"""
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
