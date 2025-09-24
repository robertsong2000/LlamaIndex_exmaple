#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen 基础示例 - 使用通义千问模型
展示如何使用 LlamaIndex 配合 Qwen 模型进行文档问答
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from qwen_utils import (
    setup_qwen_llamaindex,
    load_documents,
    create_qwen_index,
    create_qwen_retriever,
    generate_qwen_response,
    save_qwen_index,
    load_qwen_index,
    check_qwen_environment
)

def create_qwen_sample_documents():
    """创建 Qwen 专用的示例文档"""
    sample_data_dir = "data"
    os.makedirs(sample_data_dir, exist_ok=True)
    
    # 创建关于中国文化的示例文档
    chinese_culture_content = """
# 中国传统文化简介

## 中国文化的特点

中国文化是世界上最古老、最丰富的文化之一，有着五千多年的历史。

### 核心价值观
- 和谐：追求人与自然、人与人之间的和谐
- 礼仪：重视礼节和传统习俗
- 家庭：强调家庭观念和孝道
- 教育：崇尚学习和知识传承

### 传统节日
1. **春节**：中国最重要的传统节日
2. **中秋节**：团圆和感恩的节日
3. **端午节**：纪念屈原的传统节日
4. **清明节**：祭祖和缅怀先人的节日

### 传统艺术
- 书法：中国独特的艺术形式
- 国画：注重意境和神韵的绘画
- 京剧：融合唱念做打的传统戏曲
- 茶艺：源远流长的茶文化

## 现代发展
中国文化在保持传统的同时，也在不断创新和发展。
"""
    
    # 创建关于人工智能的中文文档
    ai_chinese_content = """
# 人工智能在中国的发展

## 发展历程

中国的人工智能发展经历了几个重要阶段：

### 起步阶段 (1950s-1980s)
- 主要进行基础理论研究
- 学习国外先进经验
- 建立初步的研究体系

### 发展阶段 (1990s-2010s)
- 开始产业化应用
- 政府加大支持力度
- 企业逐步参与研发

### 快速发展阶段 (2010s-至今)
- 国家政策大力支持
- 企业投入大幅增加
- 应用场景不断丰富

## 主要成就

### 技术创新
- 计算机视觉技术世界领先
- 自然语言处理快速发展
- 语音识别技术成熟应用

### 产业应用
- 智能制造深入推进
- 智慧城市广泛建设
- 数字经济蓬勃发展
"""
    
    # 写入文件
    files_content = [
        ("chinese_culture.txt", chinese_culture_content),
        ("ai_development_china.txt", ai_chinese_content)
    ]
    
    for filename, content in files_content:
        filepath = os.path.join(sample_data_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"已创建文档: {filepath}")
    
    return sample_data_dir

def query_qwen_documents_local(retriever, question):
    """查询文档并返回答案（本地实现，避免命名冲突）"""
    if not retriever:
        print("检索器未初始化")
        return
    
    print(f"\n问题: {question}")
    
    try:
        # 执行检索，获取相关文档节点
        nodes = retriever.retrieve(question)
        
        # 使用 Qwen 工具生成答案
        if nodes:
            response = generate_qwen_response(question, nodes)
            print(f"答案: {response}")
            
            # 显示相关的文档片段
            print("\n相关文档片段:")
            for i, node in enumerate(nodes, 1):
                print(f"\n文档 {i}:")
                print(f"  文件: {node.metadata.get('file_name', '未知')}")
                print(f"  相似度: {node.score:.3f}")
                print(f"  内容: {node.text[:200]}...")
        else:
            print("未找到相关文档")
            
    except Exception as e:
        print(f"查询出错: {e}")
        return None

def main():
    """主函数"""
    print("=" * 60)
    print("LlamaIndex + Qwen (通义千问) 基础示例")
    print("=" * 60)
    
    # 0. 检查环境配置
    print("\n0. 检查环境配置...")
    if not check_qwen_environment():
        print("❌ 环境配置检查失败")
        return
    
    # 1. 配置 Qwen 设置
    print("\n1. 配置 Qwen 模型...")
    if not setup_qwen_llamaindex():
        print("❌ Qwen 配置失败")
        return
    print("✅ Qwen 配置成功")
    
    # 2. 创建或加载文档
    print("\n2. 准备文档数据...")
    data_dir = "data"
    
    # 如果 data 目录为空，创建示例文档
    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        print("检测到 data 目录为空，创建 Qwen 示例文档...")
        create_qwen_sample_documents()
    
    # 3. 加载文档
    print("\n3. 加载文档...")
    documents = load_documents(data_dir)
    
    if not documents:
        print("❌ 没有可用的文档，程序退出")
        return
    
    # 4. 创建索引
    print("\n4. 创建向量索引...")
    try:
        index = create_qwen_index(documents)
        if not index:
            print("❌ 索引创建失败")
            return
        print("索引创建成功！")
    except Exception as e:
        print(f"❌ 索引创建失败: {e}")
        return
    
    # 5. 创建检索器
    print("\n5. 创建检索器...")
    try:
        retriever = create_qwen_retriever(index, similarity_top_k=3)
        if not retriever:
            print("❌ 检索器创建失败")
            return
        print("检索器创建成功！")
    except Exception as e:
        print(f"❌ 检索器创建失败: {e}")
        return
    
    # 6. 保存索引
    print("\n6. 保存索引...")
    save_qwen_index(index)
    
    # 7. 交互式问答
    print("\n7. 开始问答（输入 'quit' 退出）...")
    print("-" * 40)
    
    sample_questions = [
        "中国传统文化有哪些核心价值观？",
        "人工智能在中国的发展经历了哪些阶段？",
        "中国的传统节日有哪些？",
        "人工智能在智能制造方面有哪些应用？",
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
        
        # 检查是否输入了数字来选择示例问题
        if question.isdigit():
            question_num = int(question)
            if 1 <= question_num <= len(sample_questions):
                question = sample_questions[question_num - 1]
                print(f"使用示例问题 {question_num}: {question}")
            else:
                print(f"请输入 1-{len(sample_questions)} 之间的数字")
                continue
        elif not question:
            print("请输入有效的问题")
            continue
        
        # 查询文档
        print("\n" + "="*50)
        query_qwen_documents_local(retriever, question)
        print("="*50 + "\n")
    
    print("\nQwen 示例结束！")

if __name__ == "__main__":
    main()