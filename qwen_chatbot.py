#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen 聊天机器人示例
使用通义千问模型构建智能对话系统
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine import CondenseQuestionChatEngine
from qwen_utils import (
    setup_qwen_llamaindex,
    load_documents,
    create_qwen_index,
    create_qwen_retriever,
    create_qwen_query_engine,
    generate_qwen_response,
    save_qwen_index,
    load_qwen_index,
    check_qwen_environment
)

class QwenChatbot:
    """Qwen 聊天机器人"""
    
    def __init__(self, data_dir="data", index_storage_dir="index_storage"):
        """初始化聊天机器人"""
        self.data_dir = data_dir
        self.index_storage_dir = index_storage_dir
        self.index = None
        self.chat_engine = None
        self.memory = None
        
        # 配置 Qwen 设置
        self.setup_qwen()
        
    def setup_qwen(self):
        """配置 Qwen 模型"""
        print("配置 Qwen 模型...")
        # 检查环境配置
        if not check_qwen_environment():
            print("❌ 环境配置检查失败")
            return False
        
        if not setup_qwen_llamaindex():
            print("❌ Qwen 模型配置失败")
            return False
            
        print("✅ Qwen 配置成功")
        return True
        
    def create_qwen_memory(self):
        """创建 Qwen 聊天记忆"""
        return ChatMemoryBuffer.from_defaults(
            token_limit=4000,
            chat_store_key="qwen_chat_session"
        )
        
    def initialize_chatbot(self):
        """初始化聊天机器人"""
        print("\n初始化聊天机器人...")
        
        # 1. 加载或创建索引
        if os.path.exists(self.index_storage_dir) and os.listdir(self.index_storage_dir):
            print("加载现有索引...")
            self.index = load_qwen_index(self.index_storage_dir)
        else:
            print("创建新索引...")
            documents = load_documents(self.data_dir)
            if documents:
                self.index = create_qwen_index(documents)
                if self.index:
                    save_qwen_index(self.index, self.index_storage_dir)
                else:
                    print("❌ 索引创建失败")
                    return False
            else:
                print("❌ 没有可用的文档")
                return False
        
        if not self.index:
            print("❌ 索引创建失败")
            return False
            
        # 2. 创建查询引擎
        query_engine = create_qwen_query_engine(self.index)
        if not query_engine:
            print("❌ 查询引擎创建失败")
            return False
        
        # 3. 创建聊天记忆
        self.memory = self.create_qwen_memory()
        
        # 4. 创建聊天引擎
        # 注意：CondenseQuestionChatEngine 不支持 system_prompt 参数
        self.chat_engine = CondenseQuestionChatEngine.from_defaults(
            query_engine=query_engine,
            memory=self.memory,
            verbose=True
        )
        
        print("✅ 聊天机器人初始化成功")
        return True
        
    def chat(self, message):
        """与聊天机器人对话"""
        if not self.chat_engine:
            return "聊天机器人未初始化，请先初始化。"
            
        try:
            response = self.chat_engine.chat(message)
            return response.response
        except Exception as e:
            return f"抱歉，处理您的消息时出现错误: {str(e)}"
            
    def reset_memory(self):
        """重置聊天记忆"""
        if self.memory:
            self.memory.reset()
            print("✅ 聊天记忆已重置")
            
    def get_chat_history(self):
        """获取聊天历史"""
        if self.memory:
            return self.memory.get_all()
        return []

def create_qwen_chatbot_documents():
    """创建 Qwen 聊天机器人专用文档"""
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    
    # 创建产品手册
    product_manual = """
# 智能助手产品手册

## 产品概述
本智能助手基于通义千问大模型，专为中文用户设计。

## 主要功能

### 1. 文档问答
- 基于上传的文档提供准确回答
- 支持多种文档格式
- 智能理解文档内容

### 2. 多轮对话
- 保持对话上下文
- 理解复杂问题
- 提供连贯回答

### 3. 中文优化
- 原生中文理解
- 中文语义分析
- 中文文化背景

## 使用方法

### 基本问答
直接输入问题，系统会根据文档内容回答。

### 高级功能
- 使用"/help"查看帮助
- 使用"/reset"重置对话
- 使用"/history"查看历史

## 注意事项
- 请确保问题与文档相关
- 系统会优先使用文档内容回答
- 超出文档范围的问题会明确说明
"""
    
    # 创建技术文档
    technical_doc = """
# 技术架构说明

## 系统架构

### 前端界面
- 用户友好的交互界面
- 实时响应用户输入
- 支持多轮对话显示

### 后端服务
- 基于 LlamaIndex 框架
- 集成通义千问模型
- 高效的文档检索

### 数据存储
- 向量数据库存储
- 高效的相似度搜索
- 可扩展的存储方案

## 核心算法

### 文档处理
1. 文档解析和预处理
2. 文本分块和向量化
3. 构建向量索引

### 查询处理
1. 查询理解和分析
2. 向量相似度搜索
3. 上下文生成回答

## 性能优化

### 响应速度
- 预构建索引加速查询
- 高效的向量搜索算法
- 智能的缓存机制

### 准确性
- 高质量的中文模型
- 精确的文档检索
- 智能的上下文理解
"""
    
    # 写入文件
    files_content = [
        ("product_manual.txt", product_manual),
        ("technical_documentation.txt", technical_doc)
    ]
    
    for filename, content in files_content:
        filepath = os.path.join(data_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"已创建文档: {filepath}")
    
    return data_dir

def main():
    """主函数"""
    print("=" * 60)
    print("Qwen 聊天机器人示例")
    print("=" * 60)
    
    # 创建示例文档
    print("\n1. 创建示例文档...")
    data_dir = create_qwen_chatbot_documents()
    
    # 初始化聊天机器人
    print("\n2. 初始化聊天机器人...")
    chatbot = QwenChatbot(data_dir=data_dir)
    
    if not chatbot.initialize_chatbot():
        print("❌ 聊天机器人初始化失败")
        return
    
    # 交互式聊天
    print("\n3. 开始聊天（输入 'quit' 退出）...")
    print("可用命令:")
    print("  /help - 显示帮助")
    print("  /reset - 重置对话记忆")
    print("  /history - 显示对话历史")
    print("-" * 40)
    
    # 示例对话
    sample_questions = [
        "这个产品的主要功能是什么？",
        "系统是如何处理文档的？",
        "这个聊天机器人支持哪些命令？",
        "技术架构包含哪些部分？",
    ]
    
    print("示例问题:")
    for i, question in enumerate(sample_questions, 1):
        print(f"{i}. {question}")
    print()
    
    while True:
        # 获取用户输入
        message = input("您: ").strip()
        
        if message.lower() in ['quit', 'exit', '退出']:
            print("感谢您的使用，再见！")
            break
            
        # 处理特殊命令
        if message == "/help":
            print("\n帮助信息:")
            print("- 直接输入问题与聊天机器人对话")
            print("- 使用 '/reset' 重置对话记忆")
            print("- 使用 '/history' 查看对话历史")
            print("- 输入 'quit' 退出程序")
            print()
            continue
            
        elif message == "/reset":
            chatbot.reset_memory()
            print("对话记忆已重置\n")
            continue
            
        elif message == "/history":
            history = chatbot.get_chat_history()
            print("\n对话历史:")
            if history:
                for item in history:
                    print(f"- {item}")
            else:
                print("暂无对话历史")
            print()
            continue
            
        elif not message:
            print("请输入有效的问题\n")
            continue
        
        # 与聊天机器人对话
        print("思考中...")
        response = chatbot.chat(message)
        print(f"助手: {response}\n")
    
    print("\nQwen 聊天机器人示例结束！")

if __name__ == "__main__":
    main()