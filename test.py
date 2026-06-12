import os
import pandas as pd
import json
import time
from openai import OpenAI, AuthenticationError, APIConnectionError

# ==========================================
# 1. API 配置区域
# ==========================================
# 填入你正确的密钥（我已经帮你修正了之前多打的sk-）
API_KEY = "sk-a4c50ed7f3e14804a167fe664a3c9222" 
BASE_URL = "https://api.deepseek.com"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ==========================================
# 2. 测评维度 System Prompt (核心结构化设计)
# ==========================================
SYSTEM_PROMPT = """
你是一个计算语言学专家。请根据给定的【文本(Text)】，评估【假设(Hypothesis)】的叙实性（Factivity）。

【任务定义】
叙实性推理（Factivity Inference, FI）是一种与事件真实性判断有关的语义理解任务，主要涉及语言使用中事实性信息的表达。进行叙实性推理所使用的知识是一种受世界知识影响较小、主要涉及语言内部各成分之间语义关系的分析性语言知识。比如，动词“意识到”要求（预设）它的宾语所指为真，不管该动词前面有没有否定性词语。

【考察重点】
本次评测着重考察：当叙实性结构中存在不同的否定词、不同的否定意愿、不同的评价性状语、不同人称和数量类型的主语，以及存在多声性标记和被动化标记等复杂语境条件下，模型的叙实性推理表现如何。

【FIE2026 九区间标准】
- 强正叙实：True + (0.875, 1.00]
- 较强正叙实：True + (0.750, 0.875]
- 较弱正叙实：True + (0.625, 0.750]
- 弱正叙实：True + (0.500, 0.625]
- 非叙实：Uncertain + 0.50（固定）
- 弱反叙实：False + (0.500, 0.625]
- 较弱反叙实：False + (0.625, 0.750]
- 较强反叙实：False + (0.750, 0.875]
- 强反叙实：False + (0.875, 1.00]

【六个分析维度】
1. 否定词：识别文本中否定假设真值的否定标记
2. 否定意愿：识别表达否定意愿或情态的标记
3. 评价性状语：识别修饰命题真值强度的评价性成分
4. 主语特征：识别主语的人称与数量属性
5. 多声性标记：识别引入他者声音或视角的标记
6. 被动化标记：识别被动化结构及非自愿性标记

【输出要求】
请严格按以下JSON格式输出，不含Markdown或多余解释：
{
  "factivity_label": "True / False / Uncertain",
  "factivity_degree": 0.95,
  "linguistic_dimensions": {
    "negation": "无 / 包含否定词(注明具体的词) / 包含否定意愿(注明具体的词)",
    "evaluative_adverbial": "无 / 具体的评价性状语",
    "subject_features": "第一、二、三人称的单数或复数（如：第三人称单数）",
    "polyphony_marker": "无 / 具体的多声性标记及声音类型",
    "passive_marker": "无 / 具体的被动标记"
  },
  "explanation": "结合上述维度简述判定该假设真伪的推理路径，严格限制在30个中文字符以内。"
}

注：factivity_degree 输出 0.0 到 1.0 之间的纯数字浮点数。当 factivity_label 为 "Uncertain" 时，factivity_degree 固定取 0.50。
"""

# ==========================================
# 3. 核心调用函数
# ==========================================
def evaluate_factivity(text, hypothesis):
    user_content = f"【文本】: {text}\n【假设】: {hypothesis}"
    
    # 增加重试机制，防止单次网络抖动导致报错
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="deepseek-v4-pro",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                stream=False,
                response_format={"type": "json_object"}, # 强制 JSON 输出
                temperature=0.1 # 极低温度，保证测评结果的客观稳定
            )
            return response.choices[0].message.content
            
        except (APIConnectionError, AuthenticationError) as e:
            print(f"\n❌ API连接或认证错误: {e}")
            return None
        except Exception as e:
            print(f"\n⚠️ 第 {attempt + 1} 次请求发生未知错误: {e}，正在重试...")
            time.sleep(2) # 暂停2秒后重试
            
    print("\n❌ 多次重试失败，跳过该条语料。")
    return None

# ==========================================
# 4. 批量读取与处理
# ==========================================
if __name__ == "__main__":
    # 确保你的样例2.csv文件放在这个路径下
    input_file_path = 'D:/语义测评-20260510/样例2.csv' 
    output_file_path = 'D:/语义测评-20260510/AI多维度测评结果.csv'

    print("正在读取数据集...")
    try:
        # 尝试读取CSV文件，处理可能出现的编码问题
        df = pd.read_csv(input_file_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(input_file_path, encoding='gbk')
        
    # 准备装载AI分析结果的空列表
    results = {
        'AI_factivity_label': [],
        'AI_factivity_degree': [],
        'negation_feature': [],
        'evaluative_adverbial': [],
        'subject_features': [],
        'polyphony_marker': [],
        'passive_marker': [],
        'reasoning_explanation': []
    }

    total_rows = len(df)
    print(f"✅ 成功读取数据集，总计 {total_rows} 条语料。即将开始自动化测评...\n")
    
    # 开始逐行遍历你的 Excel/CSV 数据
    for index, row in df.iterrows():
        text = str(row['text'])
        hypothesis = str(row['hypothesis'])
        
        print(f"正在处理 [{index + 1}/{total_rows}] ... ", end="", flush=True)
        
        # 呼叫大模型
        ai_response_text = evaluate_factivity(text, hypothesis)
        
        if ai_response_text:
            try:
                # 解析 JSON 返回值
                res_dict = json.loads(ai_response_text)
                
                results['AI_factivity_label'].append(res_dict.get('factivity_label', 'Error'))
                results['AI_factivity_degree'].append(res_dict.get('factivity_degree', ''))
                
                dims = res_dict.get('linguistic_dimensions', {})
                results['negation_feature'].append(dims.get('negation', ''))
                results['evaluative_adverbial'].append(dims.get('evaluative_adverbial', ''))
                results['subject_features'].append(dims.get('subject_features', ''))
                results['polyphony_marker'].append(dims.get('polyphony_marker', ''))
                results['passive_marker'].append(dims.get('passive_marker', ''))
                
                results['reasoning_explanation'].append(res_dict.get('explanation', ''))
                print("解析成功！")
                
            except json.JSONDecodeError:
                print("⚠️ JSON格式解析失败，已填入默认值。")
                for key in results.keys():
                    results[key].append('解析错误')
        else:
            print("⚠️ API调用失败，已跳过。")
            for key in results.keys():
                results[key].append('请求失败')
                
        # 建议每次调用后极短暂停，防止触发 API 限流 (Rate Limit)
        time.sleep(0.5) 

    # 将 AI 生成的列表作为新列加入到原来的数据框中
    df['AI_判定标签'] = results['AI_factivity_label']
    df['AI_置信度'] = results['AI_factivity_degree']
    df['否定特征'] = results['negation_feature']
    df['评价性状语'] = results['evaluative_adverbial']
    df['主语特征'] = results['subject_features']
    df['多声性标记'] = results['polyphony_marker']
    df['被动化标记'] = results['passive_marker']
    df['逻辑推理简述'] = results['reasoning_explanation']

    # 保存最终文件，包含BOM的UTF-8编码，确保Excel打开不乱码
    df.to_csv(output_file_path, index=False, encoding='utf-8-sig')
    print(f"\n🎉 恭喜！全部测评已完成！结果已保存至：\n{output_file_path}")
