# -*- coding: utf-8 -*-
"""
Created on Fri Jun 12 11:29:37 2026

@author: dell
"""

import pandas as pd
import json
import re

# ==========================================
# 1. 配置文件路径（运行前请确认 Excel 路径）
# ==========================================
file_input = r"C:\Users\dell\Desktop\0612推理测试\输出_对照组提取结果_补全排序版_全部标注 (1).xlsx" # <--- 请替换为你实际的 Excel 文件名
file_output = r"C:\Users\dell\Desktop\output.json"

# ==========================================
# 2. 读取并清洗数据
# ==========================================
df = pd.read_excel(file_input)
df.columns = df.columns.str.strip()  # 清理表头多余空格

# 定义你表格中对应的真实列名
col_id = 'id'
col_factivity = '命题A为TRUE/FALSE/UNCERTAIN'
col_confidence = '置信度'

# 初始化新表
df_clean = pd.DataFrame()

# 2.1 先填入 id，撑开表格行数
df_clean['id'] = df[col_id].astype(int)

# 2.2 再填入 track (由于 id 已经确定了行数，这里不会再出现 NaN)
df_clean['track'] = "pr"

# 整理列顺序，让 track 在前
df_clean = df_clean[['track', 'id']]

# 2.3 factivity 字段（清理空格并强制大写）
df_clean['factivity'] = df[col_factivity].astype(str).str.strip().str.upper()

# 2.4 confidence 字段（转换为小数）
confidence_num = pd.to_numeric(df[col_confidence], errors='coerce')
# 自动处理百分制：如果是 95，就变成 0.95
confidence_num = confidence_num.apply(lambda x: x / 100.0 if x > 1 else x)
df_clean['confidence'] = confidence_num

# ==========================================
# 3. 强制官方规则注入
# ==========================================
# 规则 A：当 factivity 为 UNCERTAIN 时，置信度强制锁死为 0.50
df_clean.loc[df_clean['factivity'] == 'UNCERTAIN', 'confidence'] = 0.50

# 【新增规则 B】：数值不能包含 1 本身。如果达到或超过 1.0，强制压回到 0.99
df_clean.loc[df_clean['confidence'] >= 1.0, 'confidence'] = 0.99

# 规则 C：确保其他数值四舍五入保留两位小数
df_clean['confidence'] = df_clean['confidence'].round(2)

# ==========================================
# 4. 导出为官方指定的 JSON 格式
# ==========================================
# 将 DataFrame 转换为标准的字典列表格式: [{"track": "pr", "id": 1, ...}, ...]
records = df_clean.to_dict(orient='records')

# 将数据序列化为带有缩进的漂亮 JSON 字符串
json_str = json.dumps(records, ensure_ascii=False, indent=2)

# 【细节补丁】：强制用正则补齐后缀 0 (如 0.50, 0.90)
json_str = re.sub(r'"confidence": 0\.5\b', '"confidence": 0.50', json_str)
json_str = re.sub(r'"confidence": (\d\.\d)\b', r'"confidence": \g<1>0', json_str)

# 写入最终的 output.json 文件
with open(file_output, 'w', encoding='utf-8') as f:
    f.write(json_str)

print(f"✅ 一键转换完美结束！")
print(f"📁 已成功生成官方提交文件：{file_output}")