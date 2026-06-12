# CIE 叙实性推理自动测评脚本

本项目用于批量评估中文文本中假设命题的叙实性（Factivity）。脚本会读取包含 `text` 和 `hypothesis` 字段的数据集，调用兼容 OpenAI SDK 的聊天补全接口，并将模型返回的叙实性标签、置信度和语言学维度分析写入 CSV 结果文件。

## 文件说明

- `main_raw.py`：串行版本，逐条调用 API，适合小规模数据或调试。
- `main_multithreading.py`：多线程版本，使用线程池并发调用 API，适合批量数据处理。
- `prompts/`：提示词目录。脚本会自动扫描其中的 `prompt_*.md` 文件，并在运行开始时让用户选择。
- `.env.example`：环境变量示例文件，不包含真实密钥。
- `test_factivity_scripts.py`：轻量测试，验证环境变量读取、提示词选择、输出路径和多线程结果顺序。
- `TrainingDataset/`：训练或样例数据目录。

## 环境准备

建议使用 Python 3.10 或更高版本。

安装依赖：

```bash
pip install pandas openai
```

创建本地 `.env`：

```bash
cp .env.example .env
```

然后编辑 `.env`：

```env
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-v4-pro
MAX_WORKERS=10
```

说明：

- `OPENAI_API_KEY`：API 密钥。
- `OPENAI_BASE_URL`：API 服务地址。
- `OPENAI_MODEL`：调用的模型名称。
- `MAX_WORKERS`：多线程版本的并发线程数，默认建议为 `10`。

`.env` 已加入 `.gitignore`，不要提交真实密钥。

## 输入数据格式

当前脚本读取 CSV 文件，并要求至少包含以下两列：

| 列名 | 含义 |
| --- | --- |
| `text` | 原始文本 |
| `hypothesis` | 需要判断叙实性的假设命题 |

示例：

```csv
text,hypothesis
老张并没有注意到她今天穿了一件红色的连衣裙。,她今天穿了一件红色的连衣裙。
他错误地认为地球是平的。,地球是平的。
```

## 运行方式

### 串行版本

```bash
python main_raw.py
```

串行版本会逐条处理数据，速度较慢，但日志更容易跟踪，适合调试。启动后会先让你选择本次运行使用的提示词。

### 多线程版本

```bash
python main_multithreading.py
```

多线程版本会根据 `.env` 中的 `MAX_WORKERS` 并发请求 API。输出结果会按原始输入行顺序写回，不会因为并发完成顺序不同而打乱数据。启动后同样会先让你选择本次运行使用的提示词。

如果想调整并行数量，直接修改 `.env`：

```env
MAX_WORKERS=5
```

数值必须是大于 0 的整数。接口限流或失败增多时，建议调低这个值。

## 提示词切换

两个脚本启动后都会自动扫描 `prompts/` 目录下的 `prompt_*.md` 文件，例如：

```text
prompts/prompt_1/prompt_1.md
prompts/prompt_2/prompt_2.md
prompts/prompt_3/prompt_3.md
```

运行开始时会显示可选列表：

```text
请选择本次运行使用的提示词：
[1] prompts/prompt_1/prompt_1.md
[2] prompts/prompt_2/prompt_2.md
[3] prompts/prompt_3/prompt_3.md
请输入序号，直接回车默认使用 [1]:
```

直接回车会默认使用排序后的第一个提示词，也就是 `prompt_1.md`。

### 添加新的提示词

新增提示词时，按下面的规则放入 `prompts/` 即可：

```text
prompts/prompt_4/prompt_4.md
```

脚本会递归扫描 `prompts/`，只识别文件名符合 `prompt_*.md` 的 Markdown 文件，并按数字顺序排序。新增提示词后不需要修改 Python 代码。

注意：当前结果解析逻辑仍按 `prompt_1` 的 JSON 输出结构写入 CSV。如果新的提示词返回不同 JSON 字段，脚本会把缺失字段写为空，或在非 JSON 输出时标记为 `解析错误`。如果要让 `prompt_2`、`prompt_3` 输出不同表头，需要再扩展对应的解析和输出字段逻辑。

## 输入输出路径

目前两个脚本中的输入路径仍在代码底部配置：

```python
input_file_path = 'D:/语义测评-20260510/样例2.csv'
```

如果在 macOS 或 Linux 上运行，需要把路径改成本机实际路径，例如：

```python
input_file_path = './data/input.csv'
```

输出文件会自动写入项目根目录下的 `output/` 文件夹，文件名会带运行时间戳：

```text
output/AI多维度测评结果_MMDD_HHMM.csv
```

例如：

```text
output/AI多维度测评结果_0612_1939.csv
```

`output/` 已加入 `.gitignore`，运行结果不会被默认提交到 Git。

## 输出字段

脚本会在原始数据后追加以下列：

| 输出列 | 含义 |
| --- | --- |
| `AI_判定标签` | 模型判断的叙实性标签：True / False / Uncertain |
| `AI_置信度` | 模型输出的叙实性程度 |
| `否定特征` | 否定词或否定意愿相关特征 |
| `评价性状语` | 评价性状语分析 |
| `主语特征` | 主语人称和数量特征 |
| `多声性标记` | 多声性或他者视角标记 |
| `被动化标记` | 被动化结构标记 |
| `逻辑推理简述` | 30 字以内的简要推理说明 |

输出文件使用 `utf-8-sig` 编码，便于 Excel 直接打开时正常显示中文。

## 测试与检查

运行单元测试：

```bash
python -m unittest test_factivity_scripts.py
```

运行语法检查：

```bash
python -m py_compile main_raw.py main_multithreading.py test_factivity_scripts.py
```

测试不会调用真实 API。

## 注意事项

- 多线程会提高处理速度，但也更容易触发接口限流；如果请求失败增多，可以调低 `MAX_WORKERS`。
- 当前脚本要求模型严格返回 JSON。如果模型返回非 JSON 文本，该行会被标记为 `解析错误`。
- 如果 API 连接失败或认证失败，该行会被标记为 `请求失败`。
- `main_multithreading.py` 会使用线程本地 OpenAI client，避免多个线程共享同一个 client 对象。
- `main_raw.py` 和 `main_multithreading.py` 是独立脚本；多线程版本不依赖导入串行版本。
