#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen 高级 RAG 示例
展示如何使用 LlamaIndex 配合 Qwen 模型实现高级检索增强生成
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
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from qwen_config import setup_qwen_settings
from utils import (
    load_documents,
    create_index,
    save_index,
    load_index
)

def create_advanced_qwen_prompts():
    """创建高级的 Qwen 专用提示模板"""
    
    # 中文问答提示模板
    qa_prompt_template = """\
你是一位专业的中文问答助手。请根据提供的上下文信息，准确、详细地回答用户的问题。

上下文信息:
{context_str}

用户问题:
{query_str}

回答要求:
1. 使用中文回答
2. 基于提供的上下文信息
3. 如果上下文中没有相关信息，请明确说明
4. 回答要准确、详细、有帮助
5. 可以引用上下文中的具体内容

回答:
"""
    
    # 摘要提示模板
    summary_prompt_template = """\
你是一位专业的中文文档摘要专家。请根据提供的上下文信息，生成简洁、准确的摘要。

上下文信息:
{context_str}

摘要要求:
1. 使用中文生成摘要
2. 提取关键信息和主要观点
3. 保持简洁明了
4. 突出重要内容
5. 摘要长度控制在100-200字

摘要:
"""
    
    # 多轮对话提示模板
    conversation_prompt_template = """\
你是一位智能的对话助手。请根据对话历史和提供的上下文信息，回答用户的问题。

对话历史:
{chat_history}

上下文信息:
{context_str}

用户问题:
{query_str}

回答要求:
1. 考虑对话历史，保持上下文连贯
2. 基于提供的上下文信息
3. 使用中文回答
4. 回答要自然、流畅
5. 如果问题超出上下文范围，请明确说明

回答:
"""
    
    return {
        "qa": PromptTemplate(qa_prompt_template),
        "summary": PromptTemplate(summary_prompt_template),
        "conversation": PromptTemplate(conversation_prompt_template)
    }

def create_advanced_query_engine(index, prompt_type="qa"):
    """创建高级查询引擎"""
    
    # 配置检索器
    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=5,
    )
    
    # 配置后处理器
    node_postprocessors = [
        SimilarityPostprocessor(similarity_cutoff=0.7)
    ]
    
    # 获取提示模板
    prompts = create_advanced_qwen_prompts()
    
    # 配置响应合成器
    response_synthesizer = get_response_synthesizer(
        text_qa_template=prompts.get(prompt_type, prompts["qa"]),
        response_mode="compact",
        verbose=True
    )
    
    # 创建查询引擎
    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer,
        node_postprocessors=node_postprocessors,
    )
    
    return query_engine

def create_advanced_qwen_documents():
    """创建高级的 Qwen 示例文档"""
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    
    # 创建学术研究文档
    research_paper = """
# 人工智能在医疗诊断中的应用研究

## 摘要

随着人工智能技术的快速发展，其在医疗诊断领域的应用越来越广泛。本文综述了AI在医疗诊断中的主要应用、技术挑战和未来发展方向。

## 1. 引言

医疗诊断是医学实践的核心环节，准确的诊断对患者的治疗和康复至关重要。传统诊断方法主要依赖医生的经验和知识，但存在主观性强、效率低等问题。

## 2. AI在医疗诊断中的应用

### 2.1 医学影像诊断
- **X射线图像分析**: AI可以自动识别骨折、肺炎等疾病
- **CT扫描**: 用于检测肿瘤、脑出血等病变
- **MRI分析**: 辅助诊断神经系统疾病
- **病理切片**: 自动识别癌细胞和异常组织

### 2.2 临床决策支持
- **症状分析**: 基于患者症状提供诊断建议
- **药物推荐**: 根据患者情况推荐合适药物
- **风险评估**: 预测疾病发展趋势

### 2.3 基因组学分析
- **基因序列分析**: 识别致病基因
- **个性化治疗**: 基于基因信息制定治疗方案
- **药物研发**: 加速新药开发过程

## 3. 技术挑战

### 3.1 数据质量
- 医疗数据的不完整性
- 标注数据的稀缺性
- 数据隐私保护要求

### 3.2 模型可解释性
- 深度学习模型的"黑盒"特性
- 医疗决策的可追溯性要求
- 医生对AI结果的信任度

### 3.3 法规监管
- 医疗器械审批流程
- 临床验证标准
- 责任归属问题

## 4. 未来展望

### 4.1 技术发展趋势
- 多模态数据融合
- 联邦学习技术应用
- 边缘计算部署

### 4.2 应用场景扩展
- 远程医疗诊断
- 预防性医疗
- 精准医疗

## 5. 结论

AI在医疗诊断中的应用前景广阔，但仍需要克服技术、法规和伦理等多方面的挑战。未来需要加强产学研合作，推动AI医疗技术的健康发展。

## 参考文献
[1] Topol, E. J. (2019). Deep medicine: how artificial intelligence can make healthcare human again. Basic Books.
[2] Liu, X., et al. (2019). A comparison of deep learning performance against health-care professionals in detecting diseases from medical imaging. The Lancet, 394(10028), 274-281.
"""
    
    # 创建市场分析报告
    market_analysis = """
# 2024年中国新能源汽车市场分析报告

## 执行摘要

2024年中国新能源汽车市场继续保持强劲增长势头，全年销量突破800万辆，同比增长35%。本报告深入分析了市场现状、竞争格局、技术趋势和未来展望。

## 1. 市场概况

### 1.1 销量数据
- **总销量**: 806万辆，同比增长35.2%
- **渗透率**: 35.7%，创历史新高
- **月度增长**: 呈现稳步上升趋势

### 1.2 细分市场
- **纯电动汽车**: 占比68%，约548万辆
- **插电混动**: 占比32%，约258万辆
- **燃料电池**: 占比0.1%，约8000辆

## 2. 竞争格局分析

### 2.1 品牌排名
1. **比亚迪**: 市场占有率28.5%
2. **特斯拉**: 市场占有率12.3%
3. **理想汽车**: 市场占有率8.7%
4. **蔚来**: 市场占有率6.2%
5. **小鹏**: 市场占有率5.8%

### 2.2 价格区间分布
- **10-20万元**: 占比45%，主流市场
- **20-30万元**: 占比28%，中高端市场
- **30万元以上**: 占比15%，高端市场
- **10万元以下**: 占比12%，入门级市场

## 3. 技术发展分析

### 3.1 电池技术
- **能量密度**: 平均达到180Wh/kg
- **快充技术**: 30分钟充电80%成为标配
- **电池寿命**: 质保期普遍达到8年/16万公里

### 3.2 智能化水平
- **L2级自动驾驶**: 渗透率超过60%
- **智能座舱**: 语音交互普及率85%
- **OTA升级**: 95%车型支持远程升级

### 3.3 续航里程
- **平均续航**: 450公里，同比提升15%
- **最长续航**: 超过700公里
- **冬季续航**: 平均衰减控制在25%以内

## 4. 基础设施发展

### 4.1 充电桩建设
- **公共充电桩**: 保有量达到280万个
- **私人充电桩**: 安装率达到75%
- **快充桩比例**: 占比35%，同比提升8个百分点

### 4.2 换电站布局
- **换电站数量**: 超过3000座
- **主要运营商**: 蔚来、奥动、吉利
- **换电时间**: 平均3-5分钟

## 5. 政策环境

### 5.1 国家政策
- **购置税减免**: 延续至2027年
- **双积分政策**: 持续推动电动化转型
- **充电基础设施**: 纳入新基建重点领域

### 5.2 地方政策
- **限牌城市**: 新能源车牌指标倾斜
- **补贴政策**: 地方补贴逐步退出
- **使用便利**: 路权优惠政策持续

## 6. 挑战与机遇

### 6.1 主要挑战
- **成本压力**: 原材料价格波动
- **供应链**: 芯片短缺问题
- **充电焦虑**: 长途出行便利性
- **安全性**: 电池安全和数据安全

### 6.2 发展机遇
- **出海机会**: 国际市场拓展
- **技术突破**: 固态电池商业化
- **商业模式**: 车电分离等新模式
- **产业融合**: 与能源、ICT深度融合

## 7. 未来展望

### 7.1 2025年预测
- **销量预测**: 1000万辆，渗透率45%
- **技术趋势**: 800V平台普及，L3级自动驾驶落地
- **市场格局**: 中国品牌市占率超过70%

### 7.2 长期趋势
- **智能化**: 成为核心竞争力
- **全球化**: 中国车企加速出海
- **生态化**: 构建产业生态圈
- **绿色化**: 全生命周期碳中和

## 8. 投资建议

### 8.1 投资方向
- **电池技术**: 固态电池、钠离子电池
- **智能化**: 自动驾驶、智能座舱
- **基础设施**: 充电、换电、储能
- **出海布局**: 本地化生产、品牌建设

### 8.2 风险提示
- 技术路线变化风险
- 政策调整风险
- 市场竞争加剧风险
- 供应链安全风险
"""
    
    # 写入文件
    files_content = [
        ("medical_ai_research.txt", research_paper),
        ("new_energy_vehicle_market.txt", market_analysis)
    ]
    
    for filename, content in files_content:
        filepath = os.path.join(data_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"已创建高级文档: {filepath}")
    
    return data_dir

def main():
    """主函数"""
    print("=" * 60)
    print("Qwen 高级 RAG 示例")
    print("=" * 60)
    
    # 1. 配置 Qwen 设置
    print("\n1. 配置 Qwen 模型...")
    settings = setup_qwen_settings()
    
    if not settings:
        print("❌ Qwen 配置失败，程序退出")
        return
    
    print("✅ Qwen 配置成功")
    
    # 2. 创建高级文档
    print("\n2. 创建高级示例文档...")
    data_dir = create_advanced_qwen_documents()
    
    # 3. 加载文档
    print("\n3. 加载文档...")
    documents = load_documents(data_dir)
    
    if not documents:
        print("❌ 没有可用的文档，程序退出")
        return
    
    # 4. 创建索引
    print("\n4. 创建向量索引...")
    index = create_index(documents)
    
    if not index:
        print("❌ 索引创建失败，程序退出")
        return
    
    # 5. 创建高级查询引擎
    print("\n5. 创建高级查询引擎...")
    query_engine = create_advanced_query_engine(index, prompt_type="qa")
    
    if not query_engine:
        print("❌ 高级查询引擎创建失败，程序退出")
        return
    
    # 6. 保存索引
    print("\n6. 保存索引...")
    save_index(index)
    
    # 7. 交互式查询
    print("\n7. 开始高级问答（输入 'quit' 退出）...")
    print("可用提示类型: qa, summary, conversation")
    print("-" * 40)
    
    # 示例问题
    sample_questions = [
        ("qa", "人工智能在医疗诊断中面临哪些技术挑战？"),
        ("summary", "请总结新能源汽车市场的发展现状"),
        ("qa", "2024年中国新能源汽车的渗透率是多少？"),
        ("qa", "医疗AI在影像诊断方面有哪些具体应用？"),
    ]
    
    print("示例问题:")
    for i, (prompt_type, question) in enumerate(sample_questions, 1):
        print(f"{i}. [{prompt_type}] {question}")
    print()
    
    current_prompt_type = "qa"
    
    while True:
        # 获取用户输入
        user_input = input("请输入问题 (或 'type:xxx' 切换提示类型): ").strip()
        
        if user_input.lower() in ['quit', 'exit', '退出']:
            print("感谢使用，再见！")
            break
            
        # 切换提示类型
        if user_input.startswith("type:"):
            new_type = user_input[5:].strip()
            if new_type in ["qa", "summary", "conversation"]:
                current_prompt_type = new_type
                query_engine = create_advanced_query_engine(index, prompt_type=current_prompt_type)
                print(f"✅ 已切换到 {current_prompt_type} 提示类型\n")
            else:
                print("❌ 无效的提示类型，请使用: qa, summary, conversation\n")
            continue
            
        if not user_input:
            print("请输入有效的问题\n")
            continue
        
        # 查询文档
        print(f"\n[{current_prompt_type}] 查询中...")
        print("="*60)
        try:
            response = query_engine.query(user_input)
            print(f"回答:\n{response}")
            
            # 显示检索到的文档信息
            if hasattr(response, 'source_nodes') and response.source_nodes:
                print("\n参考文档:")
                for i, node in enumerate(response.source_nodes, 1):
                    print(f"{i}. {node.metadata.get('file_name', '未知文档')}")
                    print(f"   相似度: {node.score:.3f}")
                    print(f"   内容片段: {node.text[:100]}...")
                    print()
                    
        except Exception as e:
            print(f"查询出错: {str(e)}")
            
        print("="*60 + "\n")
    
    print("\nQwen 高级 RAG 示例结束！")

if __name__ == "__main__":
    main()