"""
企业知识库问答系统 - Streamlit 前端

运行：streamlit run app.py
"""

import os
import streamlit as st
from rag_core import KnowledgeBaseEngine

UPLOADS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)

st.set_page_config(page_title="企业知识库问答助手", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="正在加载知识库引擎（首次加载较慢，需加载 Embedding 与 Rerank 模型）...")
def load_engine():
    return KnowledgeBaseEngine()


engine = load_engine()

# ─────────────────────────────────────────
# 侧边栏：知识库管理
# ─────────────────────────────────────────
with st.sidebar:
    st.title("📚 知识库管理")

    # 显示上次操作的反馈（st.rerun() 后从 session_state 读取）
    if "upload_msg" in st.session_state:
        msg = st.session_state.pop("upload_msg")
        if msg.get("added"):
            st.success(f"✅ 新增 {msg['added']} 个文档，共 {msg['chunks']} 个文本块")
        if msg.get("restored"):
            st.success(f"✅ 源文件已补存（已索引）：{', '.join(msg['restored'])}")
        if msg.get("skipped"):
            st.info(f"ℹ️ 已跳过（已存在）：{', '.join(msg['skipped'])}")
        if msg.get("error"):
            st.error(msg["error"])

    st.markdown("**已索引文档：**")
    indexed_docs = engine.list_documents()
    if indexed_docs:
        for name in indexed_docs:
            st.markdown(f"- {name}")
    else:
        st.caption("（暂无文档）")

    st.divider()
    st.markdown("**上传新文档（PDF）**")
    uploaded_files = st.file_uploader(
        "选择 PDF 文件（可多选）", type=["pdf"],
        accept_multiple_files=True, label_visibility="collapsed"
    )

    if uploaded_files:
        if st.button("📥 添加到知识库", use_container_width=True):
            already_indexed = set(engine.list_documents())
            skipped, restored, added, total_chunks = [], [], 0, 0
            error_msg = None
            for uploaded_file in uploaded_files:
                save_path = os.path.join(UPLOADS_DIR, uploaded_file.name)
                if uploaded_file.name in already_indexed:
                    if not os.path.exists(save_path):
                        # 向量库有记录但源文件丢失，补存源文件
                        with open(save_path, "wb") as f:
                            f.write(uploaded_file.getvalue())
                        restored.append(uploaded_file.name)
                    else:
                        skipped.append(uploaded_file.name)
                    continue
                try:
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.getvalue())
                    with st.spinner(f"正在向量化 {uploaded_file.name} ..."):
                        n_chunks = engine.add_pdf(save_path, source_name=uploaded_file.name)
                    total_chunks += n_chunks
                    added += 1
                    already_indexed.add(uploaded_file.name)  # 防止本批次内重复
                except Exception as e:
                    error_msg = f"处理 {uploaded_file.name} 出错：{e}"
                    break
            st.session_state["upload_msg"] = {
                "added": added, "chunks": total_chunks,
                "skipped": skipped, "restored": restored, "error": error_msg,
            }
            st.rerun()

    st.divider()
    st.markdown(
        "**RAG 流水线**\n\n"
        "1️⃣ 混合召回（语义 + BM25 + RRF）→ top-20\n\n"
        "2️⃣ Cross-Encoder Rerank → top-4\n\n"
        "3️⃣ LLM 生成答案"
    )

# ─────────────────────────────────────────
# 主区域：聊天问答
# ─────────────────────────────────────────
st.title("💬 企业知识库问答助手")
st.caption("基于混合检索（语义+BM25）+ Cross-Encoder Rerank 的 RAG 问答系统")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📎 引用来源（耗时 {msg['latency_ms']} ms）"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**{src['source_name']}** · 第{src['page']}页\n\n"
                        f"> {src['preview']}..."
                    )

if question := st.chat_input("请输入你的问题，例如：CLAUDE.md 的作用是什么？"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("检索中..."):
            result = engine.ask(question)
        st.markdown(result["answer"])
        with st.expander(f"📎 引用来源（耗时 {result['latency_ms']} ms）"):
            for src in result["sources"]:
                st.markdown(
                    f"**{src['source_name']}** · 第{src['page']}页\n\n"
                    f"> {src['preview']}..."
                )

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "latency_ms": result["latency_ms"],
    })
