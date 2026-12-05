
import argparse
from pathlib import Path

import chromadb
from pypdf import PdfReader
from openai import OpenAI


# =========================
# 1. 基础配置
# =========================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROMPT_FILE = BASE_DIR / "prompts" / "rag_prompt.txt"
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "rag_kb"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 3

LLM_BASE_URL = "http://127.0.0.1:8080/v1"
LLM_MODEL = r"C:\Users\mayih\Desktop\AIOT课程作业\AIOT_Lab2\models\Qwen3.5-2B-Q4_K_M.gguf"

# =========================
# 2. 文档加载
# =========================

def load_documents():
    """读取 data 文件夹中的 TXT 和 PDF 文件。"""

    documents = []

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"知识库目录不存在：{DATA_DIR}")

    files = sorted(
        list(DATA_DIR.glob("*.txt")) +
        list(DATA_DIR.glob("*.pdf"))
    )

    for file_path in files:
        try:
            if file_path.suffix.lower() == ".txt":
                text = file_path.read_text(
                    encoding="utf-8",
                    errors="replace"
                )

            elif file_path.suffix.lower() == ".pdf":
                reader = PdfReader(str(file_path))
                text = "\n".join(
                    page.extract_text() or ""
                    for page in reader.pages
                )

            else:
                continue

            if text.strip():
                documents.append({
                    "text": text,
                    "source": file_path.name
                })

        except Exception as e:
            print(f"[警告] 读取文件失败：{file_path.name}，原因：{e}")

    if not documents:
        raise ValueError("知识库中没有读取到有效的 TXT 或 PDF 文档。")

    print(
        f"[文档] 共加载 {len(documents)} 个文件："
        f"{[doc['source'] for doc in documents]}"
    )

    return documents


# =========================
# 3. 文本分块
# =========================

def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """使用滑动窗口切分文本，优先在段落边界断开。"""

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))

        if end < len(text):
            boundary = text.rfind(
                "\n",
                start + size // 2,
                end
            )

            if boundary > start:
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start = end - overlap if end < len(text) else end

    return chunks


# =========================
# 4. 构建 Chroma 向量数据库
# =========================

def build_vector_db():
    """加载文档、分块、向量化并持久化到 Chroma。"""

    documents = load_documents()

    all_chunks = []
    all_ids = []
    all_metadatas = []

    for doc in documents:
        chunks = split_text(doc["text"])

        for index, chunk in enumerate(chunks):
            chunk_id = f"{doc['source']}_{index}"

            all_chunks.append(chunk)
            all_ids.append(chunk_id)

            all_metadatas.append({
                "source": doc["source"],
                "chunk_index": index
            })

    if not all_chunks:
        raise ValueError("没有生成有效的文本块。")

    # 创建持久化向量数据库
    client = chromadb.PersistentClient(
        path=str(DB_DIR)
    )

    # 删除旧集合，避免重复写入
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME
    )

    # Chroma 使用内置嵌入模型自动向量化
    collection.add(
        ids=all_ids,
        documents=all_chunks,
        metadatas=all_metadatas
    )

    print(f"[分块] 共生成 {len(all_chunks)} 个文本块")
    print(f"[入库] 共 {collection.count()} 个文本块已写入向量库")
    print(f"[路径] {DB_DIR}")


# =========================
# 5. 语义检索
# =========================

def retrieve(query, top_k=TOP_K):
    """根据用户问题检索最相关的文本片段。"""

    client = chromadb.PersistentClient(
        path=str(DB_DIR)
    )

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME
        )
    except Exception as e:
        raise RuntimeError(
            "向量库不存在，请先运行 python main.py build"
        ) from e

    count = collection.count()

    if count == 0:
        raise RuntimeError("向量数据库为空，请重新执行 build。")

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, count)
    )

    retrieved_docs = results["documents"][0]
    retrieved_metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    context_parts = []

    print("\n========== 检索结果 ==========")

    for i, (doc, metadata, distance) in enumerate(
        zip(retrieved_docs, retrieved_metadatas, distances),
        start=1
    ):
        source = metadata["source"]

        print(f"\n[片段 {i}] 来源：{source}")
        print(f"距离：{distance:.4f}")
        print(doc)

        context_parts.append(
            f"来源文件：{source}\n检索内容：\n{doc}"
        )

    print("\n==============================\n")

    return "\n\n---\n\n".join(context_parts)


# =========================
# 6. 提示词模板组装
# =========================

def render_prompt(context, query):
    """读取外部提示模板并填充动态变量。"""

    if not PROMPT_FILE.exists():
        raise FileNotFoundError(
            f"提示词文件不存在：{PROMPT_FILE}"
        )

    template = PROMPT_FILE.read_text(
        encoding="utf-8"
    )

    prompt = template.replace(
        "{context}", context
    ).replace(
        "{query}", query
    )

    return prompt


# =========================
# 7. 调用本地大语言模型
# =========================


def generate(prompt):
    """通过 OpenAI 兼容接口调用本地 llama-server。"""

    client = OpenAI(
        base_url=LLM_BASE_URL,
        api_key="not-needed",
        timeout=1800
    )

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_tokens=512
        )

        message = response.choices[0].message

        return (
            message.content
            or getattr(message, "reasoning_content", None)
            or ""
        )

    except Exception as e:
        print("\n========== 模型接口错误详情 ==========")
        print("错误类型：", type(e).__name__)
        print("错误信息：", str(e))

        if hasattr(e, "response"):
            print("服务器返回：", e.response.text)

        print("======================================\n")
        raise

# =========================
# 8. RAG 问答主流程
# =========================


def answer(query, chat_history=None):
    """执行支持多轮上下文的 RAG 问答。"""

    if chat_history is None:
        chat_history = []

    print(f"\n[问题] {query}")

    # 第一步：整理最近的对话历史
    recent_history = chat_history[-3:]

    history_text = "\n".join(
        f"用户：{q}\n助手：{a}"
        for q, a in recent_history
    )

    # 第二步：结合历史对话进行语义检索
    if history_text:
        retrieval_query = (
            history_text + "\n当前问题：" + query
        )
    else:
        retrieval_query = query

    context = retrieve(retrieval_query)

    # 第三步：组装 RAG 提示词
    prompt = render_prompt(context, query)

    if history_text:
        prompt = (
            "以下是此前的对话历史，仅用于理解当前问题的上下文和指代关系：\n"
            + history_text
            + "\n\n请结合历史对话理解用户的当前问题。"
            "回答中的事实必须以本轮检索到的知识库内容为依据，"
            "不得将历史对话中的模型回答当作未经验证的事实。\n\n"
            + prompt
        )

    # 第四步：调用本地大模型
    print("[生成] 正在调用本地大模型，请稍候...\n")

    result = generate(prompt)

    print("========== RAG 回答 ==========")
    print(result)
    print("==============================\n")

    return result


# =========================
# 9. 命令行交互入口
# =========================

def main():
    parser = argparse.ArgumentParser(
        description="基于 ChromaDB 和本地大模型的 RAG Agent"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # build：构建向量数据库
    subparsers.add_parser(
        "build",
        help="构建知识库向量数据库"
    )

    # query：单次问答
    query_parser = subparsers.add_parser(
        "query",
        help="执行单次知识库问答"
    )

    query_parser.add_argument(
        "question",
        help="输入需要查询的问题"
    )

    # chat：多轮交互
    subparsers.add_parser(
        "chat",
        help="进入交互式问答模式"
    )

    args = parser.parse_args()

    if args.command == "build":
        build_vector_db()

    elif args.command == "query":
        answer(args.question)

    elif args.command == "chat":
        print("RAG Agent 已启动！输入 exit 退出。")

        chat_history = []

        while True:
            question = input("\n请输入问题：").strip()

            if question.lower() in ["exit", "quit"]:
                print("已退出 RAG Agent。")
                break

            if not question:
                continue

            try:
                result = answer(question, chat_history)

                # 保存本轮对话
                chat_history.append((question, result))

                # 只保留最近3轮对话
                chat_history = chat_history[-3:]

            except Exception as e:
                print(f"[错误] {e}")
            

if __name__ == "__main__":
    main()
