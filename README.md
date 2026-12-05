# AIOT Lab3 - RAG Agent

## 1. 项目简介

本项目是基于检索增强生成（RAG）的本地知识问答系统，使用 Chroma 构建向量数据库，通过 llama.cpp 部署本地大语言模型，实现基于知识库的检索与问答。

## 2. 技术框架

- Python
- ChromaDB：向量数据库
- llama.cpp：本地大语言模型推理
- Qwen3.5-2B-Q4_K_M：本地生成模型
- OpenAI 兼容 API：模型接口调用

## 3. 项目结构

```text
rag-agent/
├── main.py
├── requirements.txt
├── data/
│   └── knowledge_base.txt
├── prompts/
│   └── rag_prompt.txt
└── README.md
```

## 4. 环境配置

创建并激活 Python 虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

安装项目依赖：

```powershell
pip install -r requirements.txt
```

## 5. 运行方法

### （1）构建向量数据库

```powershell
python main.py build
```

### （2）启动本地模型服务

```powershell
llama serve -m "模型文件路径" --host 127.0.0.1 --port 8080 --reasoning off
```

### （3）单次问答

```powershell
python main.py query "什么是 RAG？"
```

### （4）多轮交互问答

```powershell
python main.py chat
```

输入 `exit` 退出交互模式。

## 6. 主要功能

- TXT、PDF 知识文档加载
- 文本分块与向量化
- Chroma 向量数据库存储
- 语义检索
- 提示词模板组装
- 本地大语言模型生成回答
- 知识库来源标注与知识库外问题拒答
