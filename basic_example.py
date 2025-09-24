#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LlamaIndex 基础示例
展示如何使用 LlamaIndex 进行文档加载、索引构建和问答
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (
    setup_llamaindex,
    load_documents,
    create_index,
    create_query_engine,
    query_documents,
    save_index,
    load_index
)

def create_sample_documents():
    """创建示例文档用于测试"""
    sample_data_dir = "data"
    os.makedirs(sample_data_dir, exist_ok=True)
    
    # 创建示例文本文件
    sample_content = """
# 人工智能简介

人工智能（AI）是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。

## 主要领域

### 机器学习
机器学习是人工智能的核心技术之一，它使计算机能够从数据中学习并改进其性能，而无需明确编程。

### 深度学习
深度学习是机器学习的一个子集，使用多层神经网络来模拟人脑的学习过程。

### 自然语言处理
自然语言处理（NLP）使计算机能够理解、解释和生成人类语言。

## 应用场景

- 智能助手（如 Siri、Alexa）
- 推荐系统
- 自动驾驶汽车
- 医疗诊断
- 金融风控

## 未来发展

人工智能正在快速发展，未来将在更多领域发挥重要作用，包括教育、科研、环境保护等。
"""
    
    sample_file = os.path.join(sample_data_dir, "ai_introduction.txt")
    with open(sample_file, "w", encoding="utf-8") as f:
        f.write(sample_content)
    
    print(f"已创建示例文档: {sample_file}")
    return sample_data_dir

def main():
    """主函数"""
    print("=" * 50)
    print("LlamaIndex 基础示例")
    print("=" * 50)
    
    # 1. 设置 LlamaIndex
    print("\n1. 设置 LlamaIndex...")
    setup_llamaindex()
    
    # 2. 创建或加载文档
    print("\n2. 加载文档...")
    data_dir = "data"
    
    # 如果 data 目录为空，创建示例文档
    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        print("检测到 data 目录为空，创建示例文档...")
        create_sample_documents()
    
    documents = load_documents(data_dir)
    
    if not documents:
        print("没有可用的文档，程序退出")
        return
    
    # 3. 创建索引
    print("\n3. 创建向量索引...")
    index = create_index(documents)
    
    if not index:
        print("索引创建失败，程序退出")
        return
    
    # 4. 创建查询引擎
    print("\n4. 创建查询引擎...")
    query_engine = create_query_engine(index)
    
    if not query_engine:
        print("查询引擎创建失败，程序退出")
        return
    
    # 5. 保存索引（可选）
    print("\n5. 保存索引...")
    save_index(index)
    
    # 6. 交互式问答
    print("\n6. 开始问答（输入 'quit' 退出）...")
    print("-" * 30)
    
    sample_questions = [
        "什么是人工智能？",
        "机器学习有哪些应用场景？",
        "深度学习与机器学习有什么区别？",
        "人工智能在医疗领域有哪些应用？",
        "未来人工智能会如何发展？"
    ]
    
    print("示例问题:")
    for i, question in enumerate(sample_questions, 1):
        print(f"{i}. {question}")
    print()
    
    while True:
        # 获取用户输入
        question = input("请输入问题: ").strip()
        
        if question.lower() in ['quit', 'exit', '退出']:
            print("感谢使用，再见！")
            break
        
        if not question:
            print("请输入有效的问题")
            continue
        
        # 查询文档
        print("\n" + "="*50)
        query_documents(query_engine, question)
        print("="*50 + "\n")
    
    print("\n程序结束！")

if __name__ == "__main__":
    main()