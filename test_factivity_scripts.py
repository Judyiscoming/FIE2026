import json
import os
import sys
import tempfile
import types
import unittest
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


class MultithreadingTests(unittest.TestCase):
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
