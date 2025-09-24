import os
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.core.callbacks import CallbackManager, LlamaDebugHandler
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# 加载环境变量
load_dotenv()

def setup_llamaindex():
    """配置 LlamaIndex 设置"""
    # 设置调试处理器
    llama_debug = LlamaDebugHandler(print_trace_on_end=True)
    callback_manager = CallbackManager([llama_debug])
    
    # 配置 LLM 和嵌入模型
    Settings.llm = OpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
        temperature=0.1
    )
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    Settings.callback_manager = callback_manager
    
    return Settings

def load_documents(data_dir="data"):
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

def create_index(documents):
    """创建向量索引"""
    if not documents:
        print("没有文档可供索引")
        return None
    
    print("正在创建向量索引...")
    try:
        index = VectorStoreIndex.from_documents(documents)
        print("索引创建成功！")
        return index
    except Exception as e:
        print(f"创建索引时出错: {e}")
        return None

def create_query_engine(index):
    """创建查询引擎"""
    if not index:
        return None
    
    print("正在创建查询引擎...")
    try:
        query_engine = index.as_query_engine(
            similarity_top_k=3,  # 返回最相似的3个结果
            response_mode="compact"  # 紧凑模式响应
        )
        print("查询引擎创建成功！")
        return query_engine
    except Exception as e:
        print(f"创建查询引擎时出错: {e}")
        return None

def query_documents(query_engine, question):
    """查询文档"""
    if not query_engine:
        print("查询引擎未初始化")
        return None
    
    print(f"问题: {question}")
    print("正在查询文档...")
    
    try:
        response = query_engine.query(question)
        print(f"回答: {response}")
        
        # 显示检索到的相关文档片段
        if hasattr(response, 'source_nodes') and response.source_nodes:
            print("\n相关文档片段:")
            for i, node in enumerate(response.source_nodes):
                print(f"\n片段 {i+1}:")
                print(f"文件: {node.metadata.get('file_name', '未知')}")
                print(f"相似度: {node.score:.4f}")
                print(f"内容: {node.text[:200]}...")
        
        return response
    except Exception as e:
        print(f"查询时出错: {e}")
        return None

def save_index(index, index_dir="index_storage"):
    """保存索引到磁盘"""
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

def load_index(index_dir="index_storage"):
    """从磁盘加载索引"""
    if not os.path.exists(index_dir):
        print(f"索引目录 {index_dir} 不存在")
        return None
    
    try:
        from llama_index.core import StorageContext, load_index_from_storage
        
        storage_context = StorageContext.from_defaults(persist_dir=index_dir)
        index = load_index_from_storage(storage_context)
        print("索引加载成功！")
        return index
    except Exception as e:
        print(f"加载索引时出错: {e}")
        return None