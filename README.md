# LlamaIndex 示例项目

本项目提供了多个 LlamaIndex 使用示例，展示了如何使用 LlamaIndex 构建基于文档的问答系统、聊天机器人和高级 RAG 应用。

## 支持的模型

- ✅ **OpenAI** - GPT-3.5/GPT-4 系列模型
- ✅ **Qwen (通义千问)** - 阿里云 DashScope API 支持的模型

## 项目结构

```
LlamaIndex_exmaple/
├── README.md                 # 项目说明文档
├── requirements.txt          # 项目依赖
├── .env.example             # 环境变量示例
├── USAGE_GUIDE.md           # 使用指南
├── QWEN_SETUP.md            # Qwen 配置指南
├── PROJECT_SUMMARY.md       # 项目总结
├── basic_example.py         # 基础示例 (OpenAI)
├── advanced_rag.py          # 高级 RAG 示例 (OpenAI)
├── chatbot_example.py       # 聊天机器人示例 (OpenAI)
├── qwen_example.py          # Qwen 基础示例
├── qwen_advanced_rag.py     # Qwen 高级 RAG 示例
├── qwen_chatbot.py          # Qwen 聊天机器人示例
├── test_installation.py     # 安装测试脚本 (OpenAI)
├── test_qwen.py             # Qwen 模型测试脚本
├── qwen_utils.py            # Qwen 工具模块（包含配置功能）
├── data/                    # 示例文档目录
│   ├── ai_introduction.txt
│   ├── machine_learning.txt
│   ├── product_manual.txt
│   └── technical_documentation.txt
├── index_storage/           # 索引存储目录
└── logs/                    # 日志目录
```

## 快速开始

### 1. 安装依赖

```bash
# 创建虚拟环境（推荐）
python3 -m venv .venv
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
# 复制环境变量示例文件
cp .env.example .env

# 编辑 .env 文件，添加您的 API 密钥
nano .env
```

#### OpenAI 配置
```
OPENAI_API_KEY=your_openai_api_key_here
```

#### Qwen (通义千问) 配置
```
DASHSCOPE_API_KEY=your_dashscope_api_key_here
```

### 3. 运行示例

#### 安装测试
```bash
# 测试 OpenAI 连接
python3 test_installation.py

# 测试 Qwen 连接
python3 test_qwen.py
```

#### OpenAI 示例
```bash
# 基础示例
python3 basic_example.py

# 高级 RAG 示例
python3 advanced_rag.py

# 聊天机器人示例
python3 chatbot_example.py
```

#### Qwen 示例
```bash
# Qwen 基础示例
python3 qwen_example.py

# Qwen 高级 RAG 示例
python3 qwen_advanced_rag.py

# Qwen 聊天机器人示例
python3 qwen_chatbot.py
```

## 功能特性

### OpenAI 支持
- ✅ 基础文档问答系统
- ✅ 高级 RAG 功能（自定义提示、多轮对话）
- ✅ 聊天机器人（支持对话记忆）
- ✅ 中文支持
- ✅ 模块化设计
- ✅ 易于扩展

### Qwen 支持
- ✅ 原生中文优化
- ✅ 成本优势（相比 OpenAI）
- ✅ 国内网络访问稳定
- ✅ 支持人民币结算
- ✅ 完整的功能对等性

## 文档

- [使用指南](USAGE_GUIDE.md) - 详细的安装和使用说明
- [Qwen 配置指南](QWEN_SETUP.md) - Qwen 模型配置和使用指南
- [项目总结](PROJECT_SUMMARY.md) - 项目概述和学习路径

## 模型对比

| 特性 | OpenAI | Qwen |
|------|--------|------|
| 中文支持 | 良好 | 原生优化 |
| 成本 | 较高 | 较低 |
| 网络访问 | 需要代理 | 国内直连 |
| 结算方式 | 美元 | 人民币 |
| 功能完整性 | 完整 | 完整 |

## 支持

如果您遇到问题，请查看 [使用指南](USAGE_GUIDE.md) 或 [Qwen 配置指南](QWEN_SETUP.md) 中的故障排除部分，或提交 Issue。