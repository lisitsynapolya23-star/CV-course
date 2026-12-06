"""Проверяет структуру и синтаксис экзаменационного Jupyter-ноутбука.

Не требует скачивать 2-ГБ датасет, устанавливать Ultralytics или иметь GPU.
Это статическая проверка, НЕ тест качества детектора.
"""
from pathlib import Path
import ast
import json
import unittest


NOTEBOOK = (Path(__file__).resolve().parent.parent / "solutions"
            / "Экзамен_базовое_задание_object_detection.ipynb")


class ExamNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    def test_notebook_format(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertGreaterEqual(len(self.notebook["cells"]), 10)

    def test_python_cells_parse(self):
        count = 0
        for index, cell in enumerate(self.notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            # Jupyter magic %pip is intentionally not Python syntax.
            python_source = "\n".join(
                line for line in source.splitlines()
                if not line.lstrip().startswith("%")
            )
            with self.subTest(cell=index):
                ast.parse(python_source, filename=f"notebook_cell_{index}")
            count += 1
        self.assertGreaterEqual(count, 6)

    def test_key_exam_stages_exist(self):
        text = "\n".join("".join(cell["source"]) for cell in self.notebook["cells"])
        for snippet in ("YOLO(", "mosaic=", ".train(", ".val(", "split=\"test\"",
                        "lr0", "weight_decay", "DATA_YAML", "test_report.json"):
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, text)


if __name__ == "__main__":
    unittest.main()
