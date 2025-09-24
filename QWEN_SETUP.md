# Qwen (通义千问) 配置示例

## 概述

本项目已扩展支持阿里云通义千问（Qwen）模型，通过 DashScope API 进行集成。

## 配置步骤

### 1. 获取 DashScope API 密钥

1. 访问 [阿里云 DashScope](https://dashscope.console.aliyun.com/)
2. 注册并登录账号
3. 创建 API 密钥
4. 记录您的 API 密钥

### 2. 配置环境变量

编辑 `.env` 文件，添加 Qwen 配置：

```bash
# DashScope API 配置
DASHSCOPE_API_KEY=your_dashscope_api_key_here
QWEN_MODEL=qwen-plus-2025-01-25
QWEN_TEMPERATURE=0.7
QWEN_MAX_TOKENS=2048
```

### 3. 可用的 Qwen 模型

#### 聊天模型
- `qwen-turbo` - 快速响应模型
- `qwen-plus-2025-01-25` - 性能平衡模型
- `qwen-max` - 最强性能模型
- `qwen-max-2025-01-25` - 最新版本
- `qwen-long` - 长文本模型

#### 嵌入模型
- `text-embedding-v1` - 基础嵌入模型
- `text-embedding-v2` - 改进版嵌入模型

可以在 `.env` 文件中配置嵌入模型：
```bash
QWEN_EMBEDDING_MODEL=text-embedding-v2
QWEN_EMBEDDING_DIMENSION=1536
```

#### 多模态模型
- `qwen-vl-plus` - 视觉理解模型
- `qwen-vl-max` - 最强视觉模型

## 使用方法

### 基础示例

运行 Qwen 基础示例：

```bash
python3 qwen_example.py
```

### 高级配置

在您的代码中使用 Qwen 配置：

```python
from qwen_config import setup_qwen_settings

# 配置 Qwen 模型
settings = setup_qwen_settings()
if settings:
    # 现在可以使用 LlamaIndex 的所有功能
    # Settings.llm 已经是 Qwen 模型
    # Settings.embed_model 已经是 Qwen 嵌入模型
    pass
```

### 自定义模型选择

```python
import os
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# 自定义聊天模型
qwen_llm = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-max",  # 选择不同的模型
    temperature=0.3,
)

# 自定义嵌入模型
qwen_embedding = OpenAIEmbedding(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="text-embedding-v2",
)
```

## 价格信息

DashScope 采用按量付费模式：

### 聊天模型
- qwen-turbo: 约 0.002元/1k tokens
- qwen-plus: 约 0.004元/1k tokens  
- qwen-max: 约 0.02元/1k tokens

### 嵌入模型
- text-embedding: 约 0.0007元/1k tokens

*具体价格以阿里云官方定价为准*

## 优势特点

### 中文优化
- 原生中文支持，理解更准确
- 中文分词和语义理解
- 适合中文文档处理

### 成本优势
- 价格相对 OpenAI 更优惠
- 国内网络访问更稳定
- 支持人民币结算

### 技术支持
- 阿里云官方支持
- 详细的文档和示例
- 活跃的开发者社区

## 注意事项

1. **API 密钥安全**: 妥善保管您的 API 密钥，不要提交到代码仓库
2. **网络环境**: 确保能够访问阿里云 DashScope 服务
3. **额度管理**: 关注 API 调用额度和费用
4. **模型选择**: 根据需求选择合适的模型，平衡性能和成本

## 故障排除

### 常见问题

1. **API 连接失败**
   - 检查 API 密钥是否正确
   - 确认网络能够访问阿里云
   - 验证账户是否有足够余额

2. **模型响应异常**
   - 检查模型名称是否正确
   - 确认输入格式符合要求
   - 尝试调整参数设置

3. **中文显示问题**
   - 确保文件编码为 UTF-8
   - 检查终端字符集设置
   - 验证字体支持中文显示

## 相关资源

- [DashScope 官方文档](https://help.aliyun.com/document_detail/2712576.html)
- [通义千问模型介绍](https://tongyi.aliyun.com/)
- [LlamaIndex 官方文档](https://docs.llamaindex.ai/)
- [阿里云价格计算器](https://www.aliyun.com/price/product)