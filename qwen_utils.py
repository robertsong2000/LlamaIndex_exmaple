"""
Qwen 版本的 LlamaIndex 工具模块

这个模块提供了与 Qwen (通义千问) 模型兼容的 LlamaIndex 功能封装
"""

import os
from typing import List, Optional
from pathlib import Path

# 自动加载环境变量
try:
    from dotenv import load_dotenv
    # 尝试加载当前目录的 .env 文件
    env_path = Path.cwd() / '.env'
    if env_path.exists():
        load_dotenv(env_path)
        print(f"✅ 已加载环境变量文件: {env_path}")
    else:
        print("⚠️ 未找到 .env 文件，使用系统环境变量")
except ImportError:
    print("⚠️ 未安装 python-dotenv，使用系统环境变量")
    pass

# LlamaIndex 核心组件
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    Document,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.schema import NodeWithScore
from llama_index.core.llms import ChatMessage
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine

# Qwen 配置
from llama_index.llms.dashscope import DashScope
from llama_index.embeddings.dashscope import DashScopeEmbedding
from llama_index.llms.openai import OpenAI  # 用于兼容模式


def setup_qwen_embedding():
    """配置 Qwen 嵌入模型"""
    try:
        dashscope_api_key = os.getenv("DASHSCOPE_API_KEY")
        if not dashscope_api_key:
            raise ValueError("DASHSCOPE_API_KEY 未设置，请在 .env 文件中配置")
        
        embedding_model = os.getenv("QWEN_EMBEDDING_MODEL", "text-embedding-v4")
        
        # 配置 Qwen 嵌入模型
        qwen_embedding = DashScopeEmbedding(
            model_name=embedding_model,
            api_key=dashscope_api_key,
        )
        
        print(f"✅ Qwen 嵌入模型配置成功: {embedding_model}")
        return qwen_embedding
        
    except Exception as e:
        print(f"❌ Qwen 嵌入模型配置失败: {e}")
        # 如果Qwen嵌入模型失败，尝试使用本地嵌入模型
        try:
            print("🔄 尝试使用本地嵌入模型...")
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            
            # 使用中文优化的本地嵌入模型
            local_embedding = HuggingFaceEmbedding(
                model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            )
            print("✅ 本地多语言嵌入模型配置成功")
            return local_embedding
        except Exception as local_error:
            print(f"❌ 本地嵌入模型也配置失败: {local_error}")
            return None

def setup_qwen_llamaindex():
    """
    配置 LlamaIndex 使用 Qwen 模型
    使用DashScope LLM作为主要模式，失败时使用兼容模式
    """
    try:
        # 使用DashScope LLM
        print("🚀 配置DashScope LLM模式...")
        llm = DashScope(
            model=os.getenv("QWEN_MODEL", "qwen-max"),
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            temperature=float(os.getenv("QWEN_TEMPERATURE", "0.7")),
            max_tokens=int(os.getenv("QWEN_MAX_TOKENS", "2048"))
        )
        
        # 配置 Settings
        Settings.llm = llm
        
        # 配置嵌入模型
        embed_model = setup_qwen_embedding()
        if embed_model is None:
            print("❌ 嵌入模型配置失败")
            return False
        
        Settings.embed_model = embed_model
        
        print("✅ DashScope LLM模式配置成功")
        return True
        
    except Exception as e:
        print(f"⚠️ DashScope LLM模式失败: {e}")
        print("🔄 切换到兼容模式...")
        
        try:
            # 使用兼容模式
            dashscope_api_key = os.getenv("DASHSCOPE_API_KEY")
            if not dashscope_api_key:
                raise ValueError("DASHSCOPE_API_KEY 未设置")
            
            # 配置兼容模式的LLM
            compatible_llm = OpenAI(
                api_key=dashscope_api_key,
                api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
                model=os.getenv("QWEN_MODEL", "qwen-turbo"),
                temperature=float(os.getenv("QWEN_TEMPERATURE", "0.7")),
                max_tokens=int(os.getenv("QWEN_MAX_TOKENS", "2048")),
            )
            
            Settings.llm = compatible_llm
            Settings.embed_model = setup_qwen_embedding()
            
            print("✅ 兼容模式配置成功")
            return True
            
        except Exception as compat_error:
            print(f"❌ 配置失败: {compat_error}")
            return False


def load_documents(data_dir="data") -> List[Document]:
    """加载文档数据"""
    print(f"正在从 {data_dir} 目录加载文档...")
    
    # 检查目录是否存在
    if not os.path.exists(data_dir):
        print(f"警告: {data_dir} 目录不存在，创建该目录...")
        os.makedirs(data_dir)
        print(f"请在 {data_dir} 目录中添加文档文件（支持 PDF、TXT、Markdown 等格式）")
        return []
    
    # 加载文档
    try:
        documents = SimpleDirectoryReader(data_dir).load_data()
        print(f"成功加载 {len(documents)} 个文档")
        
        # 显示文档信息
        for i, doc in enumerate(documents):
            print(f"文档 {i+1}: {doc.metadata.get('file_name', '未知文件名')}")
            print(f"  内容长度: {len(doc.text)} 字符")
            if len(doc.text) > 100:
                print(f"  预览: {doc.text[:100]}...")
            print()
        
        return documents
    except Exception as e:
        print(f"加载文档时出错: {e}")
        return []


def create_qwen_index(documents: List[Document]) -> Optional[VectorStoreIndex]:
    """创建 Qwen 向量索引"""
    if not documents:
        print("没有文档可供索引")
        return None
    
    print("正在创建 Qwen 向量索引...")
    try:
        # 确保使用已配置的嵌入模型
        index = VectorStoreIndex.from_documents(
            documents,
            embed_model=Settings.embed_model,  # 使用已配置的 Qwen 嵌入模型
            show_progress=True  # 显示进度
        )
        print("索引创建成功！")
        return index
    except Exception as e:
        print(f"创建索引时出错: {e}")
        # 尝试不使用指定的嵌入模型创建索引
        try:
            print("🔄 尝试使用默认设置创建索引...")
            index = VectorStoreIndex.from_documents(documents)
            print("✅ 使用默认设置创建索引成功")
            return index
        except Exception as fallback_error:
            print(f"❌ 即使使用默认设置也失败: {fallback_error}")
            return None


def create_qwen_retriever(index: VectorStoreIndex, similarity_top_k: int = 3) -> Optional[VectorIndexRetriever]:
    """创建 Qwen 检索器"""
    if not index:
        return None
    
    print(f"正在创建 Qwen 检索器 (top_k={similarity_top_k})...")
    try:
        retriever = index.as_retriever(similarity_top_k=similarity_top_k)
        print("检索器创建成功！")
        return retriever
    except Exception as e:
        print(f"创建检索器时出错: {e}")
        return None


def create_qwen_query_engine(index: VectorStoreIndex, similarity_top_k: int = 3) -> Optional[RetrieverQueryEngine]:
    """创建 Qwen 查询引擎"""
    if not index:
        return None
    
    print(f"正在创建 Qwen 查询引擎 (top_k={similarity_top_k})...")
    try:
        # 创建检索器
        retriever = create_qwen_retriever(index, similarity_top_k)
        if not retriever:
            return None
        
        # 创建自定义查询引擎，避免使用 OpenAI 模型验证
        from llama_index.core.response_synthesizers import get_response_synthesizer
        
        # 创建响应合成器，使用我们的自定义函数
        response_synthesizer = get_response_synthesizer(
            response_mode="compact"  # 使用紧凑模式生成响应
        )
        
        # 创建查询引擎
        query_engine = RetrieverQueryEngine(
            retriever=retriever,
            response_synthesizer=response_synthesizer
        )
        print("查询引擎创建成功！")
        return query_engine
    except Exception as e:
        print(f"创建查询引擎时出错: {e}")
        return None


def generate_qwen_response(query: str, nodes: List[NodeWithScore]) -> str:
    """
    生成 Qwen 模型的回答
    
    Args:
        query: 用户查询
        nodes: 相关文档节点列表
        
    Returns:
        生成的回答
    """
    if not nodes:
        return "未找到相关文档"
    
    # 构建上下文
    context = ""
    for node in nodes:
        file_name = node.metadata.get('file_name', '未知文件')
        context += f"来自 {file_name} 的内容: {node.text}\n\n"
    
    # 构建提示
    prompt = f"""基于以下文档内容回答问题：

{context}

问题: {query}

请根据上述文档内容提供准确的答案。如果文档中没有相关信息，请明确说明。"""
    
    try:
        # 使用配置的 LLM 生成答案
        messages = [ChatMessage(role="user", content=prompt)]
        response = Settings.llm.chat(messages)
        return response.message.content
    except Exception as e:
        # 如果 LLM 调用失败，返回基于上下文的简单回答
        print(f"LLM 调用失败: {str(e)}")
        return f"基于找到的 {len(nodes)} 个文档，主要信息包括：{context[:500]}..."


def query_qwen_documents(retriever: VectorIndexRetriever, question: str) -> Optional[dict]:
    """查询 Qwen 文档"""
    if not retriever:
        print("检索器未初始化")
        return None
    
    print(f"\n问题: {question}")
    print("正在检索相关文档...")
    
    try:
        # 检索相关文档
        nodes = retriever.retrieve(question)
        print(f"找到 {len(nodes)} 个相关文档")
        
        # 生成回答
        response = generate_qwen_response(question, nodes)
        print(f"回答: {response}")
        
        # 准备返回结果
        result = {
            "query": question,
            "response": response,
            "nodes": []
        }
        
        # 添加文档信息
        for i, node in enumerate(nodes, 1):
            node_info = {
                "doc_id": i,
                "file_name": node.metadata.get('file_name', '未知文件'),
                "score": float(node.score),
                "content_preview": node.text[:200] + "..." if len(node.text) > 200 else node.text,
            }
            result["nodes"].append(node_info)
            
            # 显示文档片段
            print(f"\n文档 {i}:")
            print(f"  文件: {node_info['file_name']}")
            print(f"  相似度: {node_info['score']:.3f}")
            print(f"  内容: {node_info['content_preview']}")
        
        return result
        
    except Exception as e:
        print(f"查询时出错: {e}")
        return None


def save_qwen_index(index: VectorStoreIndex, index_dir: str = "index_storage") -> bool:
    """保存 Qwen 索引到磁盘"""
    if not index:
        return False
    
    try:
        import shutil
        if os.path.exists(index_dir):
            shutil.rmtree(index_dir)
        
        index.storage_context.persist(persist_dir=index_dir)
        print(f"索引已保存到 {index_dir} 目录")
        return True
    except Exception as e:
        print(f"保存索引时出错: {e}")
        return False


def load_qwen_index(index_dir: str = "index_storage") -> Optional[VectorStoreIndex]:
    """从磁盘加载 Qwen 索引"""
    if not os.path.exists(index_dir):
        print(f"索引目录 {index_dir} 不存在")
        return None
    
    try:
        storage_context = StorageContext.from_defaults(persist_dir=index_dir)
        index = load_index_from_storage(
            storage_context,
            embed_model=Settings.embed_model  # 使用已配置的 Qwen 嵌入模型
        )
        print("索引加载成功！")
        return index
    except Exception as e:
        print(f"加载索引时出错: {e}")
        # 尝试不使用指定的嵌入模型加载索引
        try:
            print("🔄 尝试使用默认设置加载索引...")
            storage_context = StorageContext.from_defaults(persist_dir=index_dir)
            index = load_index_from_storage(storage_context)
            print("✅ 使用默认设置加载索引成功")
            return index
        except Exception as fallback_error:
            print(f"❌ 即使使用默认设置也失败: {fallback_error}")
            return None


def check_qwen_environment():
    """检查 Qwen 环境配置"""
    print("检查 Qwen 环境配置...")
    
    # 检查 DashScope API Key
    dashscope_key = os.getenv("DASHSCOPE_API_KEY")
    if not dashscope_key:
        print("❌ DASHSCOPE_API_KEY 未设置")
        print("请在 .env 文件中添加: DASHSCOPE_API_KEY=your_api_key_here")
        return False
    else:
        print(f"✅ DASHSCOPE_API_KEY 已设置: {dashscope_key[:10]}...")
    
    # 检查其他配置
    qwen_model = os.getenv("QWEN_MODEL", "qwen-plus")
    embedding_model = os.getenv("QWEN_EMBEDDING_MODEL", "text-embedding-v2")
    
    print(f"Qwen 模型: {qwen_model}")
    print(f"嵌入模型: {embedding_model}")
    
    # 检查 OpenAI API Key（如果存在）
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        print("⚠️ 检测到 OPENAI_API_KEY，但当前使用 Qwen 模型")
    else:
        print("✅ 未检测到 OPENAI_API_KEY（这是正常的）")
    
    return True

# 便捷函数：完整的 Qwen RAG 流程
def qwen_rag_pipeline(query: str, data_dir: str = "data", index_dir: str = "index_storage", similarity_top_k: int = 3) -> Optional[dict]:
    """
    Qwen RAG 完整流程
    
    Args:
        query: 查询问题
        data_dir: 数据目录
        index_dir: 索引目录
        similarity_top_k: 返回最相似的文档数量
        
    Returns:
        查询结果字典
    """
    try:
        # 配置环境
        setup_qwen_llamaindex()
        
        # 尝试加载现有索引
        index = load_qwen_index(index_dir)
        
        if not index:
            # 如果没有索引，则构建新索引
            print("正在构建新索引...")
            documents = load_documents(data_dir)
            if not documents:
                return None
            
            index = create_qwen_index(documents)
            if not index:
                return None
            
            # 保存索引
            save_qwen_index(index, index_dir)
        
        # 创建检索器
        retriever = create_qwen_retriever(index, similarity_top_k)
        if not retriever:
            return None
        
        # 执行查询
        result = query_qwen_documents(retriever, query)
        return result
        
    except Exception as e:
        print(f"Qwen RAG 流程出错: {e}")
        return None


# 示例用法
if __name__ == "__main__":
    print("Qwen LlamaIndex 工具模块测试")
    print("=" * 50)
    
    # 检查环境配置
    if not check_qwen_environment():
        print("环境配置检查失败，请检查配置")
        exit(1)
    
    # 配置环境
    if not setup_qwen_llamaindex():
        print("❌ Qwen 环境配置失败")
        exit(1)
    
    # 测试完整流程
    result = qwen_rag_pipeline("什么是机器学习？")
    
    if result:
        print("\n✅ Qwen RAG 流程测试成功！")
        print(f"查询: {result['query']}")
        print(f"回答: {result['response'][:100]}...")
    else:
        print("\n❌ Qwen RAG 流程测试失败")