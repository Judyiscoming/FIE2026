import os
import pandas as pd
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from openai import OpenAI, AuthenticationError, APIConnectionError

# ==========================================
# 1. API 配置区域
# ==========================================
ENV_PATH = Path(__file__).resolve().parent / ".env"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_PROMPT_PATH = PROMPTS_DIR / "prompt_1" / "prompt_1.md"
OUTPUT_DIR = Path("output")
REQUIRED_ENV_VARS = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL")


@dataclass(frozen=True)
class ApiSettings:
    api_key: str
    base_url: str
    model: str


def load_dotenv(path=ENV_PATH):
    path = Path(path)
    if not path.exists():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def get_api_settings():
    missing = [name for name in REQUIRED_ENV_VARS if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"缺少必要的环境变量: {', '.join(missing)}")

    return ApiSettings(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_BASE_URL"],
        model=os.environ["OPENAI_MODEL"],
    )


load_dotenv()
_api_settings = None
_client = None


def get_client():
    global _api_settings, _client
    if _api_settings is None:
        _api_settings = get_api_settings()
    if _client is None:
        _client = OpenAI(api_key=_api_settings.api_key, base_url=_api_settings.base_url)
    return _client


def get_model():
    global _api_settings
    if _api_settings is None:
        _api_settings = get_api_settings()
    return _api_settings.model


def prompt_sort_key(path):
    stem = path.stem
    prefix = "prompt_"
    if stem.startswith(prefix):
        suffix = stem[len(prefix):]
        if suffix.isdigit():
            return (int(suffix), str(path))
    return (10**9, str(path))


def discover_prompt_files(prompts_dir=PROMPTS_DIR):
    prompts_dir = Path(prompts_dir)
    if not prompts_dir.exists():
        raise RuntimeError(f"提示词目录不存在: {prompts_dir}")

    prompt_files = [
        path
        for path in prompts_dir.rglob("prompt_*.md")
        if path.is_file()
    ]
    if not prompt_files:
        raise RuntimeError(f"未找到提示词文件: {prompts_dir}/**/prompt_*.md")

    return sorted(prompt_files, key=prompt_sort_key)


def select_prompt_file(prompts_dir=PROMPTS_DIR):
    prompt_files = discover_prompt_files(prompts_dir)

    print("请选择本次运行使用的提示词：")
    for index, path in enumerate(prompt_files, start=1):
        try:
            display_path = path.relative_to(Path(__file__).resolve().parent)
        except ValueError:
            display_path = path
        print(f"[{index}] {display_path}")

    while True:
        choice = input("请输入序号，直接回车默认使用 [1]: ").strip()
        if not choice:
            return prompt_files[0]
        if choice.isdigit():
            selected_index = int(choice)
            if 1 <= selected_index <= len(prompt_files):
                return prompt_files[selected_index - 1]
        print(f"输入无效，请输入 1 到 {len(prompt_files)} 之间的序号。")


def load_system_prompt(path=DEFAULT_PROMPT_PATH):
    path = Path(path)
    if not path.exists():
        raise RuntimeError(f"提示词文件不存在: {path}")
    return path.read_text(encoding="utf-8")


def build_output_file_path(now=None):
    now = now or datetime.now()
    return OUTPUT_DIR / f"AI多维度测评结果_{now.strftime('%m%d_%H%M')}.csv"


# ==========================================
# 2. 核心调用函数
# ==========================================
def evaluate_factivity(text, hypothesis, system_prompt):
    user_content = f"【文本】: {text}\n【假设】: {hypothesis}"
    
    # 增加重试机制，防止单次网络抖动导致报错
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = get_client().chat.completions.create(
                model=get_model(),
                messages=[
                    {"role": "system", "content": system_prompt},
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


def empty_result():
    return {
        'AI_factivity_label': [],
        'AI_factivity_degree': [],
        'negation_feature': [],
        'evaluative_adverbial': [],
        'subject_features': [],
        'polyphony_marker': [],
        'passive_marker': [],
        'reasoning_explanation': []
    }


def append_error_result(results, value):
    for key in results.keys():
        results[key].append(value)


def append_ai_response(results, ai_response_text):
    if ai_response_text:
        try:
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
            return "解析成功！"

        except json.JSONDecodeError:
            append_error_result(results, '解析错误')
            return "⚠️ JSON格式解析失败，已填入默认值。"

    append_error_result(results, '请求失败')
    return "⚠️ API调用失败，已跳过。"


def apply_results_to_dataframe(df, results):
    df['AI_判定标签'] = results['AI_factivity_label']
    df['AI_置信度'] = results['AI_factivity_degree']
    df['否定特征'] = results['negation_feature']
    df['评价性状语'] = results['evaluative_adverbial']
    df['主语特征'] = results['subject_features']
    df['多声性标记'] = results['polyphony_marker']
    df['被动化标记'] = results['passive_marker']
    df['逻辑推理简述'] = results['reasoning_explanation']
    return df


def process_dataframe(df, evaluate_func=None, system_prompt=None):
    if evaluate_func is None:
        system_prompt = system_prompt or load_system_prompt()
        evaluate_func = lambda text, hypothesis: evaluate_factivity(text, hypothesis, system_prompt)

    results = empty_result()
    total_rows = len(df)

    for index, row in df.iterrows():
        text = str(row['text'])
        hypothesis = str(row['hypothesis'])

        print(f"正在处理 [{index + 1}/{total_rows}] ... ", end="", flush=True)
        ai_response_text = evaluate_func(text, hypothesis)
        print(append_ai_response(results, ai_response_text))
        time.sleep(0.5)

    return apply_results_to_dataframe(df, results)

# ==========================================
# 3. 批量读取与处理
# ==========================================
if __name__ == "__main__":
    # 确保你的样例2.csv文件放在这个路径下
    input_file_path = 'D:/语义测评-20260510/样例2.csv'
    output_file_path = build_output_file_path()
    prompt_file_path = select_prompt_file()
    system_prompt = load_system_prompt(prompt_file_path)

    print(f"已选择提示词: {prompt_file_path}\n")

    print("正在读取数据集...")
    try:
        # 尝试读取CSV文件，处理可能出现的编码问题
        df = pd.read_csv(input_file_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(input_file_path, encoding='gbk')
        
    total_rows = len(df)
    print(f"✅ 成功读取数据集，总计 {total_rows} 条语料。即将开始自动化测评...\n")

    df = process_dataframe(df, system_prompt=system_prompt)

    # 保存最终文件，包含BOM的UTF-8编码，确保Excel打开不乱码
    output_file_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file_path, index=False, encoding='utf-8-sig')
    print(f"\n🎉 恭喜！全部测评已完成！结果已保存至：\n{output_file_path}")
