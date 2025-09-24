#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级 RAG 示例
展示 LlamaIndex 的高级功能，包括自定义提示词、多轮对话、检索优化等
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llama_index.core import (
    SimpleDirectoryReader, 
    VectorStoreIndex, 
    Settings,
    PromptTemplate,
    get_response_synthesizer
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 加载环境变量
load_dotenv()

def setup_advanced_llamaindex():
    """配置高级 LlamaIndex 设置"""
    # 配置 LLM
    Settings.llm = OpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
        temperature=0.3,  # 稍微提高温度以增加多样性
    )
    
    # 配置嵌入模型
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    
    # 配置节点解析器
    Settings.node_parser = SentenceSplitter(
        chunk_size=512,  # 较小的块大小以获得更精确的检索
        chunk_overlap=50  # 块重叠以保持上下文
    )
    
    return Settings

def create_custom_prompt_template():
    """创建自定义提示词模板"""
    qa_prompt_tmpl_str = (
        "上下文信息如下:\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "根据提供的上下文信息，请准确、简洁地回答用户的问题。\n"
        "如果上下文信息不足以回答问题，请明确说明。\n"
        "回答应该专业、友好，并且直接针对用户的问题。\n"
        "问题: {query_str}\n"
        "回答: "
    )
    
    return PromptTemplate(qa_prompt_tmpl_str)

def create_advanced_index(documents):
    """创建高级索引，包含自定义设置"""
    if not documents:
        return None
    
    print("正在创建高级向量索引...")
    
    try:
        # 使用自定义设置创建索引
        index = VectorStoreIndex.from_documents(
            documents,
            transformations=[
                SentenceSplitter(chunk_size=512, chunk_overlap=50)
            ]
        )
        
        print("高级索引创建成功！")
        return index
    except Exception as e:
        print(f"创建高级索引时出错: {e}")
        return None

def create_advanced_query_engine(index):
    """创建高级查询引擎"""
    if not index:
        return None
    
    print("正在创建高级查询引擎...")
    
    try:
        # 配置检索器
        retriever = VectorIndexRetriever(
            index=index,
            similarity_top_k=5,  # 检索更多相关文档
        )
        
        # 创建自定义提示词模板
        qa_prompt_tmpl = create_custom_prompt_template()
        
        # 配置响应合成器
        response_synthesizer = get_response_synthesizer(
            text_qa_template=qa_prompt_tmpl,
            response_mode="tree_summarize",  # 使用树形总结模式
            verbose=True
        )
        
        # 创建查询引擎
        query_engine = RetrieverQueryEngine(
            retriever=retriever,
            response_synthesizer=response_synthesizer,
        )
        
        print("高级查询引擎创建成功！")
        return query_engine
    except Exception as e:
        print(f"创建高级查询引擎时出错: {e}")
        return None

def advanced_query_with_explanation(query_engine, question):
    """高级查询，包含详细解释"""
    if not query_engine:
        return None
    
    print(f"问题: {question}")
    print("正在执行高级查询...")
    
    try:
        # 执行查询
        response = query_engine.query(question)
        
        print(f"\n回答: {response}")
        
        # 详细分析检索结果
        if hasattr(response, 'source_nodes') and response.source_nodes:
            print(f"\n检索到的文档数量: {len(response.source_nodes)}")
            print("\n详细分析:")
            
            total_score = 0
            for i, node in enumerate(response.source_nodes):
                score = node.score if hasattr(node, 'score') else 0
                total_score += score
                
                print(f"\n文档片段 {i+1}:")
                print(f"  相似度分数: {score:.4f}")
                print(f"  文件: {node.metadata.get('file_name', '未知')}")
                print(f"  内容预览: {node.text[:150]}...")
                
                # 显示元数据
                if node.metadata:
                    print(f"  元数据: {dict(list(node.metadata.items())[:3])}")
            
            print(f"\n平均相似度分数: {total_score/len(response.source_nodes):.4f}")
        
        return response
    except Exception as e:
        print(f"高级查询时出错: {e}")
        return None

def create_sample_documents():
    """创建更丰富的示例文档"""
    sample_data_dir = "data"
    os.makedirs(sample_data_dir, exist_ok=True)
    
    # 文档1: 机器学习基础
    ml_content = """
# 机器学习基础教程

## 什么是机器学习

机器学习是人工智能的一个分支，它使计算机系统能够从数据中自动学习和改进，而无需明确编程。

### 主要类型

1. **监督学习**
   - 分类（Classification）
   - 回归（Regression）

2. **无监督学习**
   - 聚类（Clustering）
   - 降维（Dimensionality Reduction）

3. **强化学习**
   - 基于奖励的学习机制

### 常见算法

- 线性回归
- 决策树
- 随机森林
- 支持向量机
- 神经网络

### 应用场景

机器学习广泛应用于图像识别、自然语言处理、推荐系统、金融风控等领域。
"""
    
    # 文档2: 深度学习详解
    dl_content = """
# 深度学习技术详解

## 深度学习概述

深度学习是机器学习的一个子领域，基于人工神经网络，特别是深度神经网络。

### 神经网络基础

神经网络由多个层组成，每层包含多个神经元。信息从输入层传递到隐藏层，最终到达输出层。

### 主要架构

1. **卷积神经网络（CNN）**
   - 主要用于图像处理
   - 包含卷积层、池化层、全连接层

2. **循环神经网络（RNN）**
   - 处理序列数据
   - 包含LSTM、GRU等变体

3. **Transformer**
   - 基于注意力机制
   - 广泛用于自然语言处理

### 训练技巧

- 数据预处理
- 正则化技术
- 优化算法选择
- 超参数调优
"""
    
    # 文档3: 自然语言处理
    nlp_content = """
# 自然语言处理导论

## NLP概述

自然语言处理是人工智能的重要分支，致力于让计算机理解、解释和生成人类语言。

### 核心技术

1. **文本预处理**
   - 分词
   - 去除停用词
   - 词干提取

2. **词向量表示**
   - Word2Vec
   - GloVe
   - FastText

3. **语言模型**
   - n-gram模型
   - 神经网络语言模型
   - Transformer模型

### 应用领域

- 机器翻译
- 情感分析
- 文本分类
- 问答系统
- 文本生成

### 挑战与趋势

处理多语言、理解上下文、处理歧义性等仍是NLP面临的主要挑战。
"""
    
    # 写入文件
    files_content = [
        ("machine_learning.txt", ml_content),
        ("deep_learning.txt", dl_content),
        ("natural_language_processing.txt", nlp_content)
    ]
    
    for filename, content in files_content:
        filepath = os.path.join(sample_data_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"已创建文档: {filepath}")
    
    return sample_data_dir

def main():
    """主函数"""
    print("=" * 60)
    print("LlamaIndex 高级 RAG 示例")
    print("=" * 60)
    
    # 1. 设置高级 LlamaIndex
    print("\n1. 设置高级 LlamaIndex...")
    setup_advanced_llamaindex()
    
    # 2. 创建或加载文档
    print("\n2. 准备文档数据...")
    data_dir = "data"
    
    # 如果 data 目录为空，创建丰富的示例文档
    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        print("检测到 data 目录为空，创建丰富的示例文档...")
        create_sample_documents()
    
    # 加载文档
    documents = SimpleDirectoryReader(data_dir).load_data()
    print(f"成功加载 {len(documents)} 个文档")
    
    # 3. 创建高级索引
    print("\n3. 创建高级索引...")
    index = create_advanced_index(documents)
    
    if not index:
        print("高级索引创建失败，程序退出")
        return
    
    # 4. 创建高级查询引擎
    print("\n4. 创建高级查询引擎...")
    query_engine = create_advanced_query_engine(index)
    
    if not query_engine:
        print("高级查询引擎创建失败，程序退出")
        return
    
    # 5. 高级查询演示
    print("\n5. 高级查询演示...")
    print("-" * 40)
    
    sample_questions = [
        "机器学习和深度学习有什么区别？",
        "请解释什么是卷积神经网络？",
        "自然语言处理面临哪些主要挑战？",
        "如何选择合适的机器学习算法？",
        "Transformer 架构有什么优势？"
    ]
    
    # 演示几个示例问题
    for i, question in enumerate(sample_questions[:3]):
        print(f"\n示例问题 {i+1}: {question}")
        print("="*60)
        advanced_query_with_explanation(query_engine, question)
        print("="*60)
        input("按 Enter 键继续下一个示例...")
    
    # 6. 交互式问答
    print("\n6. 高级交互式问答（输入 'quit' 退出）...")
    print("-" * 40)
    
    while True:
        question = input("\n请输入您的问题: ").strip()
        
        if question.lower() in ['quit', 'exit', '退出']:
            print("感谢使用高级 RAG 示例，再见！")
            break
        
        if not question:
            print("请输入有效的问题")
            continue
        
        print("\n" + "="*60)
        advanced_query_with_explanation(query_engine, question)
        print("="*60)
    
    print("\n高级 RAG 示例结束！")

if __name__ == "__main__":
    main()