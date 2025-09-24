#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen 模型测试脚本
测试 LlamaIndex 与 Qwen 模型的集成
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import openai
from dotenv import load_dotenv
from qwen_utils import setup_qwen_llamaindex

def test_qwen_connection():
    """测试 Qwen API 连接"""
    print("=" * 50)
    print("Qwen 模型连接测试")
    print("=" * 50)
    
    # 加载环境变量
    load_dotenv()
    
    # 检查 API 密钥
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("❌ 未找到 DASHSCOPE_API_KEY 环境变量")
        print("请在 .env 文件中设置 DASHSCOPE_API_KEY")
        return False
    
    print(f"✅ 找到 API 密钥: {api_key[:10]}...")
    
    # 配置 Qwen 设置
    print("\n配置 Qwen 设置...")
    success = setup_qwen_llamaindex()
    
    if not success:
        print("❌ Qwen 设置配置失败")
        return False
    
    print("✅ Qwen 设置配置成功")
    
    # 测试基本连接
    print("\n测试基本连接...")
    try:
        # 使用 OpenAI 客户端测试连接
        client = openai.OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        
        # 发送测试消息
        response = client.chat.completions.create(
            model="qwen-turbo",  # 使用较便宜的模型进行测试
            messages=[
                {"role": "user", "content": "你好，请用中文回复"}
            ],
            max_tokens=50,
            temperature=0.3
        )
        
        if response and response.choices:
            reply = response.choices[0].message.content
            print(f"✅ 连接成功！模型回复: {reply}")
            return True
        else:
            print("❌ 收到空响应")
            return False
            
    except Exception as e:
        print(f"❌ 连接失败: {str(e)}")
        return False

def test_qwen_models():
    """测试不同的 Qwen 模型"""
    print("\n" + "=" * 50)
    print("测试不同的 Qwen 模型")
    print("=" * 50)
    
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("❌ 未找到 API 密钥")
        return
    
    # 测试模型列表
    test_models = [
        "qwen-turbo",
        "qwen-plus-2025-01-25",
    ]
    
    client = openai.OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    for model in test_models:
        print(f"\n测试模型: {model}")
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": "请介绍一下你自己，用一句话"}
                ],
                max_tokens=100,
                temperature=0.3
            )
            
            if response and response.choices:
                reply = response.choices[0].message.content
                print(f"✅ {model}: {reply}")
            else:
                print(f"❌ {model}: 无响应")
                
        except Exception as e:
            print(f"❌ {model}: 错误 - {str(e)}")

def test_qwen_embeddings():
    """测试 Qwen 嵌入模型"""
    print("\n" + "=" * 50)
    print("测试 Qwen 嵌入模型")
    print("=" * 50)
    
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("❌ 未找到 API 密钥")
        return
    
    try:
        client = openai.OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        
        # 测试嵌入
        response = client.embeddings.create(
            model="text-embedding-v1",
            input=["这是一个测试句子", "这是另一个测试句子"]
        )
        
        if response and response.data:
            print(f"✅ 嵌入模型测试成功")
            print(f"   嵌入数量: {len(response.data)}")
            print(f"   嵌入维度: {len(response.data[0].embedding)}")
            print(f"   总 token 数: {response.usage.total_tokens}")
        else:
            print("❌ 嵌入测试失败")
            
    except Exception as e:
        print(f"❌ 嵌入测试出错: {str(e)}")

def test_qwen_with_context():
    """测试 Qwen 上下文理解能力"""
    print("\n" + "=" * 50)
    print("测试 Qwen 上下文理解能力")
    print("=" * 50)
    
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("❌ 未找到 API 密钥")
        return
    
    try:
        client = openai.OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        
        # 多轮对话测试
        messages = [
            {"role": "user", "content": "我的名字是张三，请记住这个名字。"},
            {"role": "assistant", "content": "好的，我会记住您的名字是张三。"},
            {"role": "user", "content": "我叫什么名字？"}
        ]
        
        response = client.chat.completions.create(
            model="qwen-plus-2025-01-25",
            messages=messages,
            max_tokens=100,
            temperature=0.3
        )
        
        if response and response.choices:
            reply = response.choices[0].message.content
            print(f"上下文测试问题: 我叫什么名字？")
            print(f"模型回复: {reply}")
            
            if "张三" in reply:
                print("✅ 上下文理解测试通过")
            else:
                print("❌ 上下文理解测试失败")
        else:
            print("❌ 上下文测试无响应")
            
    except Exception as e:
        print(f"❌ 上下文测试出错: {str(e)}")

def main():
    """主函数"""
    print("Qwen 模型集成测试")
    
    # 运行基本连接测试
    connection_success = test_qwen_connection()
    
    # 运行模型测试
    test_qwen_models()
    
    # 运行嵌入测试
    test_qwen_embeddings()
    
    # 运行上下文测试
    test_qwen_with_context()
    
    # 总结
    print("\n" + "=" * 50)
    if connection_success:
        print("✅ Qwen 模型测试完成，基本连接正常")
    else:
        print("❌ Qwen 模型测试失败，请检查配置")
    print("=" * 50)
    
    # 显示可用模型信息
    print("支持的 Qwen 模型:")
    print("- 聊天模型: qwen-turbo, qwen-plus, qwen-max")
    print("- 嵌入模型: text-embedding-v1, text-embedding-v2, text-embedding-v4")
    print()
    
    # 1. 测试基本连接
    connection_ok = test_qwen_connection()
    
    if connection_ok:
        # 2. 测试不同模型
        test_qwen_models()
        
        # 3. 测试嵌入模型
        test_qwen_embeddings()
        
        # 4. 测试上下文理解
        test_qwen_with_context()
        
        print("\n" + "=" * 50)
        print("测试完成！")
        print("=" * 50)
        print("下一步建议:")
        print("1. 运行 python3 qwen_example.py 体验基础功能")
        print("2. 运行 python3 qwen_chatbot.py 体验聊天机器人")
        print("3. 运行 python3 qwen_advanced_rag.py 体验高级功能")
        
    else:
        print("\n❌ 连接测试失败，请检查配置")
        print("请确保:")
        print("1. 已正确设置 DASHSCOPE_API_KEY")
        print("2. 网络能够访问阿里云 DashScope 服务")
        print("3. 账户有足够余额或额度")

if __name__ == "__main__":
    main()