import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from openai import OpenAI, AuthenticationError, APIConnectionError

from main_raw import (
    apply_results_to_dataframe,
    append_ai_response,
    empty_result,
    get_api_settings,
    load_dotenv,
    SYSTEM_PROMPT,
)


_thread_local = threading.local()


def get_max_workers(default=10):
    load_dotenv()
    raw_value = os.environ.get("MAX_WORKERS", str(default))
    try:
        max_workers = int(raw_value)
    except ValueError as exc:
        raise RuntimeError("MAX_WORKERS 必须是正整数") from exc

    if max_workers < 1:
        raise RuntimeError("MAX_WORKERS 必须大于 0")
    return max_workers


def get_thread_client(settings):
    if not hasattr(_thread_local, "client"):
        _thread_local.client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)
    return _thread_local.client


def evaluate_factivity(text, hypothesis, settings=None):
    settings = settings or get_api_settings()
    user_content = f"【文本】: {text}\n【假设】: {hypothesis}"

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = get_thread_client(settings).chat.completions.create(
                model=settings.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                stream=False,
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            return response.choices[0].message.content

        except (APIConnectionError, AuthenticationError) as e:
            print(f"\n❌ API连接或认证错误: {e}")
            return None
        except Exception as e:
            print(f"\n⚠️ 第 {attempt + 1} 次请求发生错误: {e}，正在重试...")
            threading.Event().wait(2)

    print("\n❌ 多次重试失败，跳过该条语料。")
    return None


def process_dataframe(df, evaluate_func=None, max_workers=None):
    settings = None
    if evaluate_func is None:
        settings = get_api_settings()
        evaluate_func = lambda text, hypothesis: evaluate_factivity(text, hypothesis, settings)

    max_workers = max_workers or get_max_workers()
    total_rows = len(df)
    rows = [
        (position, index, str(row["text"]), str(row["hypothesis"]))
        for position, (index, row) in enumerate(df.iterrows(), start=1)
    ]
    responses = [None] * len(rows)

    print(f"使用 {max_workers} 个线程开始自动化测评...\n")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_position = {
            executor.submit(evaluate_func, text, hypothesis): position
            for position, _index, text, hypothesis in rows
        }

        for future in as_completed(future_to_position):
            position = future_to_position[future]
            print(f"正在处理 [{position}/{total_rows}] ... ", end="", flush=True)
            try:
                responses[position - 1] = future.result()
                print("请求完成。")
            except Exception as e:
                responses[position - 1] = None
                print(f"⚠️ 请求异常，已跳过: {e}")

    results = empty_result()
    for response in responses:
        append_ai_response(results, response)

    return apply_results_to_dataframe(df, results)


if __name__ == "__main__":
    input_file_path = 'D:/语义测评-20260510/样例2.csv'
    output_file_path = 'D:/语义测评-20260510/AI多维度测评结果.csv'

    print("正在读取数据集...")
    try:
        df = pd.read_csv(input_file_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(input_file_path, encoding='gbk')

    total_rows = len(df)
    print(f"✅ 成功读取数据集，总计 {total_rows} 条语料。即将开始多线程测评...\n")

    df = process_dataframe(df)

    df.to_csv(output_file_path, index=False, encoding='utf-8-sig')
    print(f"\n🎉 恭喜！全部测评已完成！结果已保存至：\n{output_file_path}")
