import json
import os
import sys
import tempfile
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

openai_stub = types.ModuleType("openai")
openai_stub.OpenAI = object
openai_stub.AuthenticationError = Exception
openai_stub.APIConnectionError = Exception
sys.modules.setdefault("openai", openai_stub)

pandas_stub = types.ModuleType("pandas")
pandas_stub.read_csv = lambda *args, **kwargs: None
sys.modules.setdefault("pandas", pandas_stub)

import main_multithreading
import main_raw


class EnvConfigTests(unittest.TestCase):
    def test_load_dotenv_reads_required_api_values(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(
                "\n".join(
                    [
                        "OPENAI_API_KEY=test-key",
                        "OPENAI_BASE_URL=https://example.test",
                        "OPENAI_MODEL=test-model",
                    ]
                ),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {}, clear=True):
                main_raw.load_dotenv(env_path)
                settings = main_raw.get_api_settings()

        self.assertEqual(settings.api_key, "test-key")
        self.assertEqual(settings.base_url, "https://example.test")
        self.assertEqual(settings.model, "test-model")

    def test_get_api_settings_requires_all_values(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_BASE_URL"):
                main_raw.get_api_settings()


class PromptAndOutputPathTests(unittest.TestCase):
    def test_prompt_file_is_shared_source_for_both_scripts(self):
        prompt_path = Path("prompts/prompt_1/prompt_1.md")
        self.assertTrue(prompt_path.exists())

        prompt_text = prompt_path.read_text(encoding="utf-8")
        self.assertEqual(main_raw.load_system_prompt(), prompt_text)
        self.assertEqual(main_multithreading.load_system_prompt(), prompt_text)

        for script_path in (Path("main_raw.py"), Path("main_multithreading.py")):
            source = script_path.read_text(encoding="utf-8")
            self.assertNotIn("你是一个计算语言学专家。请根据给定的【文本(Text)】", source)

    def test_discover_prompt_files_scans_and_sorts_numbered_prompts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prompts_dir = Path(tmpdir)
            (prompts_dir / "prompt_10").mkdir()
            (prompts_dir / "prompt_2").mkdir()
            (prompts_dir / "prompt_1").mkdir()
            (prompts_dir / "prompt_10" / "prompt_10.md").write_text("10", encoding="utf-8")
            (prompts_dir / "prompt_2" / "prompt_2.md").write_text("2", encoding="utf-8")
            (prompts_dir / "prompt_1" / "prompt_1.md").write_text("1", encoding="utf-8")
            (prompts_dir / "prompt_2" / "notes.md").write_text("ignore", encoding="utf-8")

            discovered = main_raw.discover_prompt_files(prompts_dir)

        self.assertEqual(
            [path.name for path in discovered],
            ["prompt_1.md", "prompt_2.md", "prompt_10.md"],
        )

    def test_select_prompt_file_defaults_to_first_prompt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prompts_dir = Path(tmpdir)
            (prompts_dir / "prompt_1").mkdir()
            (prompts_dir / "prompt_2").mkdir()
            prompt_1 = prompts_dir / "prompt_1" / "prompt_1.md"
            prompt_2 = prompts_dir / "prompt_2" / "prompt_2.md"
            prompt_1.write_text("prompt 1", encoding="utf-8")
            prompt_2.write_text("prompt 2", encoding="utf-8")

            with patch("builtins.input", return_value=""):
                selected = main_raw.select_prompt_file(prompts_dir)

        self.assertEqual(selected, prompt_1)

    def test_select_prompt_file_accepts_user_choice(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prompts_dir = Path(tmpdir)
            (prompts_dir / "prompt_1").mkdir()
            (prompts_dir / "prompt_2").mkdir()
            prompt_1 = prompts_dir / "prompt_1" / "prompt_1.md"
            prompt_2 = prompts_dir / "prompt_2" / "prompt_2.md"
            prompt_1.write_text("prompt 1", encoding="utf-8")
            prompt_2.write_text("prompt 2", encoding="utf-8")

            with patch("builtins.input", return_value="2"):
                selected = main_raw.select_prompt_file(prompts_dir)

        self.assertEqual(selected, prompt_2)

    def test_multithread_prompt_selection_matches_raw_helpers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prompts_dir = Path(tmpdir)
            (prompts_dir / "prompt_1").mkdir()
            (prompts_dir / "prompt_3").mkdir()
            prompt_1 = prompts_dir / "prompt_1" / "prompt_1.md"
            prompt_3 = prompts_dir / "prompt_3" / "prompt_3.md"
            prompt_1.write_text("prompt 1", encoding="utf-8")
            prompt_3.write_text("prompt 3", encoding="utf-8")

            with patch("builtins.input", return_value="2"):
                selected = main_multithreading.select_prompt_file(prompts_dir)

        self.assertEqual(selected, prompt_3)

    def test_output_path_uses_output_directory_and_timestamp(self):
        now = datetime(2026, 6, 12, 19, 39)

        raw_output = main_raw.build_output_file_path(now=now)
        multithread_output = main_multithreading.build_output_file_path(now=now)

        self.assertEqual(raw_output, Path("output") / "AI多维度测评结果_0612_1939.csv")
        self.assertEqual(multithread_output, Path("output") / "AI多维度测评结果_0612_1939.csv")


class MultithreadingTests(unittest.TestCase):
    def test_multithreading_script_is_independent_from_main_raw(self):
        source = Path("main_multithreading.py").read_text(encoding="utf-8")
        self.assertNotIn("from main_raw import", source)
        self.assertIn("def discover_prompt_files", source)
        self.assertIn("def select_prompt_file", source)

    def test_process_dataframe_preserves_input_order(self):
        df = FakeDataFrame(
            [
                {"text": "text-0", "hypothesis": "hypothesis-0"},
                {"text": "text-1", "hypothesis": "hypothesis-1"},
                {"text": "text-2", "hypothesis": "hypothesis-2"},
            ]
        )

        def fake_evaluate(text, hypothesis):
            suffix = text.rsplit("-", 1)[1]
            return json.dumps(
                {
                    "factivity_label": f"label-{suffix}",
                    "factivity_degree": float(suffix),
                    "linguistic_dimensions": {
                        "negation": f"negation-{suffix}",
                        "evaluative_adverbial": f"adverbial-{suffix}",
                        "subject_features": f"subject-{suffix}",
                        "polyphony_marker": f"polyphony-{suffix}",
                        "passive_marker": f"passive-{suffix}",
                    },
                    "explanation": f"explanation-{suffix}",
                }
            )

        processed = main_multithreading.process_dataframe(
            df.copy(), evaluate_func=fake_evaluate, max_workers=2
        )

        self.assertEqual(
            processed["AI_判定标签"].tolist(), ["label-0", "label-1", "label-2"]
        )
        self.assertEqual(processed["否定特征"].tolist(), ["negation-0", "negation-1", "negation-2"])
        self.assertEqual(processed["逻辑推理简述"].tolist(), ["explanation-0", "explanation-1", "explanation-2"])


class FakeColumn:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeDataFrame:
    def __init__(self, rows):
        self.rows = rows
        self.columns = {}

    def copy(self):
        return FakeDataFrame([row.copy() for row in self.rows])

    def iterrows(self):
        for index, row in enumerate(self.rows):
            yield index, row

    def __len__(self):
        return len(self.rows)

    def __setitem__(self, key, value):
        self.columns[key] = list(value)

    def __getitem__(self, key):
        return FakeColumn(self.columns[key])


if __name__ == "__main__":
    unittest.main()
