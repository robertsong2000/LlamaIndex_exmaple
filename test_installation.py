#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单的 LlamaIndex 测试脚本
用于验证安装和基本功能
"""

import sys
import os
from pathlib import Path

def test_basic_imports():
    """测试基本导入"""
    print("测试基本导入...")
    
    try:
        # 测试基本导入
        import llama_index
        print("✅ llama_index 导入成功")
        
        from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
        print("✅ 核心组件导入成功")
        
        return True
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return False

def test_document_loading():
    """测试文档加载"""
    print("\n测试文档加载...")
    
    try:
        from llama_index.core import SimpleDirectoryReader
        
        # 检查 data 目录
        data_dir = Path("data")
        if not data_dir.exists():
            print(f"❌ data 目录不存在")
            return False
        
        # 尝试加载文档
        documents = SimpleDirectoryReader(str(data_dir)).load_data()
        print(f"✅ 成功加载 {len(documents)} 个文档")
        
        # 显示文档信息
        for i, doc in enumerate(documents):
            print(f"  文档 {i+1}: {len(doc.text)} 字符")
        
        return True
    except Exception as e:
        print(f"❌ 文档加载失败: {e}")
        return False

def test_index_creation():
    """测试索引创建"""
    print("\n测试索引创建...")
    
    try:
        from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
        
        # 加载文档
        data_dir = Path("data")
        documents = SimpleDirectoryReader(str(data_dir)).load_data()
        
        # 创建索引
        index = VectorStoreIndex.from_documents(documents)
        print("✅ 索引创建成功")
        
        # 创建查询引擎
        query_engine = index.as_query_engine()
        print("✅ 查询引擎创建成功")
        
        # 测试查询
        response = query_engine.query("什么是人工智能？")
        print(f"✅ 查询测试成功: {str(response)[:100]}...")
        
        return True
    except Exception as e:
        print(f"❌ 索引创建失败: {e}")
        return False

def check_environment():
    """检查环境"""
    print("检查环境配置...")
    
    # 检查 Python 版本
    version = sys.version_info
    print(f"Python 版本: {version.major}.{version.minor}.{version.micro}")
    
    # 检查环境变量
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key and api_key != "your_openai_api_key_here":
        print("✅ OPENAI_API_KEY 已设置")
    else:
        print("⚠️  OPENAI_API_KEY 未设置或使用了默认值")
        print("   请在 .env 文件中设置正确的 API 密钥")
    
    return True

def main():
    """主测试函数"""
    print("🧪 LlamaIndex 功能测试")
    print("="*50)
    
    # 检查环境
    check_environment()
    
    # 测试基本导入
    if not test_basic_imports():
        print("\n❌ 基本导入测试失败")
        print("请确保已安装所有依赖包")
        return False
    
    # 测试文档加载
    if not test_document_loading():
        print("\n❌ 文档加载测试失败")
        return False
    
    # 测试索引创建
    if not test_index_creation():
        print("\n❌ 索引创建测试失败")
        return False
    
    print("\n" + "="*50)
    print("🎉 所有测试通过！")
    print("✅ LlamaIndex 基本功能正常")
    print("✅ 可以运行示例程序了")
    print("="*50)
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n测试被中断")
        sys.exit(1)
    except Exception as e:
        print(f"测试失败: {e}")
        sys.exit(1)