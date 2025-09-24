#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于知识库的聊天机器人示例
展示如何使用 LlamaIndex 构建具有对话历史的智能聊天机器人
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llama_index.core import (
    SimpleDirectoryReader, 
    VectorStoreIndex, 
    Settings,
    ChatPromptTemplate,
    PromptTemplate
)
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine import CondenseQuestionChatEngine
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

class KnowledgeBaseChatbot:
    """基于知识库的聊天机器人类"""
    
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.index = None
        self.chat_engine = None
        self.memory = None
        self.setup_llamaindex()
        
    def setup_llamaindex(self):
        """配置 LlamaIndex"""
        Settings.llm = OpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
            temperature=0.7,  # 更高的温度以获得更自然的对话
        )
        Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    
    def create_chat_prompt_template(self):
        """创建聊天提示词模板"""
        chat_text_qa_msgs = [
            (
                "system",
                """你是一个专业的AI助手，基于提供的知识库信息来回答用户的问题。
                
                指导原则：
                1. 使用知识库中的准确信息回答问题
                2. 如果知识库中没有相关信息，请明确说明
                3. 保持回答专业、友好且易于理解
                4. 在适当时候提供额外的上下文信息
                5. 如果问题不清晰，可以礼貌地请求澄清
                
                记住之前的对话历史，保持对话的连贯性。""",
            ),
            (
                "user",
                """基于以下信息回答问题：
                
                上下文信息：
                {context_str}
                
                用户问题：{query_str}
                
                请提供一个详细且准确的回答。""",
            ),
        ]
        
        return ChatPromptTemplate.from_messages(chat_text_qa_msgs)
    
    def load_knowledge_base(self):
        """加载知识库"""
        print("正在加载知识库...")
        
        if not os.path.exists(self.data_dir):
            print(f"知识库目录 {self.data_dir} 不存在")
            return False
        
        try:
            documents = SimpleDirectoryReader(self.data_dir).load_data()
            print(f"成功加载 {len(documents)} 个文档")
            
            # 创建索引
            self.index = VectorStoreIndex.from_documents(documents)
            print("知识库索引创建成功")
            
            return True
        except Exception as e:
            print(f"加载知识库时出错: {e}")
            return False
    
    def create_chat_engine(self):
        """创建聊天引擎"""
        if not self.index:
            print("知识库未加载")
            return False
        
        print("正在创建聊天引擎...")
        
        try:
            # 创建内存缓冲区
            self.memory = ChatMemoryBuffer.from_defaults(token_limit=3000)
            
            # 创建聊天引擎
            self.chat_engine = CondenseQuestionChatEngine.from_defaults(
                index=self.index,
                memory=self.memory,
                verbose=True,
                system_prompt="""你是一个基于知识库的智能助手。
                
                你的特点：
                1. 基于知识库提供专业准确的回答
                2. 保持对话的连贯性和友好性
                3. 在回答中适当引用知识库内容
                4. 主动提供相关的额外信息
                5. 承认知识库的局限性
                
                请始终以专业和友好的方式与用户交流。""",
            )
            
            print("聊天引擎创建成功！")
            return True
        except Exception as e:
            print(f"创建聊天引擎时出错: {e}")
            return False
    
    def chat(self, message):
        """进行对话"""
        if not self.chat_engine:
            return "聊天引擎未初始化，请先加载知识库"
        
        try:
            response = self.chat_engine.chat(message)
            return str(response)
        except Exception as e:
            return f"对话时出错: {e}"
    
    def reset_conversation(self):
        """重置对话历史"""
        if self.memory:
            self.memory.reset()
            return "对话历史已重置"
        return "没有可重置的对话历史"
    
    def get_conversation_history(self):
        """获取对话历史"""
        if self.memory:
            return self.memory.get_all()
        return "没有对话历史"

def create_sample_documents():
    """创建聊天机器人专用的示例文档"""
    sample_data_dir = "data"
    os.makedirs(sample_data_dir, exist_ok=True)
    
    # 产品文档
    product_content = """
# 智能助手产品文档

## 产品概述

我们的智能助手是一款基于先进AI技术的产品，能够帮助用户解决各种问题。

### 主要功能

1. **问答服务**
   - 回答用户的一般性问题
   - 提供专业知识咨询
   - 解释复杂概念

2. **任务协助**
   - 帮助制定计划
   - 提供建议和指导
   - 协助解决问题

3. **学习支持**
   - 解释学习材料
   - 提供学习建议
   - 回答学术问题

### 使用指南

- 直接输入您的问题
- 提供足够的上下文信息
- 可以询问任何相关主题

### 注意事项

- 回答基于训练数据和知识库
- 某些信息可能需要验证
- 不提供法律或医疗建议
"""
    
    # 技术支持文档
    tech_content = """
# 技术支持指南

## 常见问题解答

### 1. 系统要求

- 支持现代浏览器
- 需要网络连接
- 推荐使用最新版本

### 2. 性能优化

- 响应时间取决于问题复杂度
- 复杂查询可能需要更多处理时间
- 建议清晰表述问题

### 3. 故障排除

如果遇到问题：
1. 检查网络连接
2. 重新表述问题
3. 联系技术支持

### 4. 最佳实践

- 使用清晰简洁的语言
- 提供相关背景信息
- 分步骤提出复杂问题
"""
    
    # 用户手册
    user_manual_content = """
# 用户手册

## 快速入门

欢迎使用我们的AI助手！本手册将帮助您快速上手。

### 基本使用方法

1. **开始对话**
   - 在输入框中输入您的问题
   - 点击发送或按回车键
   - 等待系统响应

2. **提问技巧**
   - 问题要具体明确
   - 提供必要的背景信息
   - 避免过于模糊的问题

3. **高级功能**
   - 可以询问多个相关问题
   - 支持连续对话
   - 可以要求详细解释

### 示例问题

- "什么是机器学习？"
- "如何学习编程？"
- "解释一下深度学习的基本概念"
- "推荐一些学习资源"

### 获得帮助

如果需要额外帮助，可以：
- 询问使用指南
- 请求示例和解释
- 寻求技术支持信息
"""
    
    # 写入文件
    files_content = [
        ("product_documentation.txt", product_content),
        ("technical_support.txt", tech_content),
        ("user_manual.txt", user_manual_content)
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
    print("基于知识库的聊天机器人示例")
    print("=" * 60)
    
    # 创建示例文档
    print("\n1. 准备知识库...")
    data_dir = "data"
    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        print("创建示例知识库文档...")
        create_sample_documents()
    
    # 创建聊天机器人
    print("\n2. 初始化聊天机器人...")
    chatbot = KnowledgeBaseChatbot(data_dir)
    
    # 加载知识库
    if not chatbot.load_knowledge_base():
        print("知识库加载失败，程序退出")
        return
    
    # 创建聊天引擎
    if not chatbot.create_chat_engine():
        print("聊天引擎创建失败，程序退出")
        return
    
    # 欢迎信息
    print("\n3. 聊天机器人已就绪！")
    print("=" * 60)
    print("🤖 欢迎使用智能助手！")
    print("我可以帮助您解答基于知识库的问题。")
    print("输入 'help' 查看帮助信息")
    print("输入 'history' 查看对话历史")
    print("输入 'reset' 重置对话")
    print("输入 'quit' 退出程序")
    print("=" * 60)
    
    # 聊天循环
    while True:
        try:
            user_input = input("\n👤 您: ").strip()
            
            if not user_input:
                continue
            
            # 处理特殊命令
            if user_input.lower() == 'quit':
                print("🤖 助手: 感谢使用，再见！")
                break
            
            elif user_input.lower() == 'help':
                help_text = """
🤖 可用命令：
- help: 显示此帮助信息
- history: 查看对话历史
- reset: 重置当前对话
- quit: 退出程序

📝 提问建议：
- 问题要具体明确
- 提供必要的背景信息
- 可以询问多个相关问题
- 支持连续对话
                """
                print(help_text)
                continue
            
            elif user_input.lower() == 'history':
                history = chatbot.get_conversation_history()
                print(f"\n📚 对话历史:\n{history}")
                continue
            
            elif user_input.lower() == 'reset':
                result = chatbot.reset_conversation()
                print(f"🤖 助手: {result}")
                continue
            
            # 正常对话
            print("🤖 助手: 正在思考...")
            response = chatbot.chat(user_input)
            print(f"🤖 助手: {response}")
            
        except KeyboardInterrupt:
            print("\n\n🤖 助手: 程序被中断，再见！")
            break
        except Exception as e:
            print(f"🤖 助手: 出现错误 - {e}")
    
    print("\n聊天机器人示例结束！")

if __name__ == "__main__":
    main()