#!/usr/bin/env python3
"""mlx_convert: the tokenizer-compat/ fallback for repos whose root tokenizer needs remote code (Qwen4)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mlx_convert import MLX_SNAPSHOT_GLOBS, promote_compat_tokenizer


class CompatTokenizerTests(unittest.TestCase):
    def test_compat_files_replace_the_remote_code_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen4Tokenizer"}))
            compat = root / "tokenizer-compat"
            compat.mkdir()
            for name in ("tokenizer.json", "vocab.json", "merges.txt", "chat_template.jinja"):
                (compat / name).write_text(name)
            (compat / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "TokenizersBackend"}))
            self.assertTrue(promote_compat_tokenizer(root))
            self.assertEqual((root / "tokenizer.json").read_text(), "tokenizer.json")
            self.assertEqual((root / "chat_template.jinja").read_text(), "chat_template.jinja")
            self.assertEqual(json.loads((root / "tokenizer_config.json").read_text())["tokenizer_class"], "TokenizersBackend")

    def test_a_root_tokenizer_is_kept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer.json").write_text("root")
            (root / "tokenizer-compat").mkdir()
            (root / "tokenizer-compat" / "tokenizer.json").write_text("compat")
            self.assertFalse(promote_compat_tokenizer(root))
            self.assertEqual((root / "tokenizer.json").read_text(), "root")

    def test_snapshot_fetches_the_compat_folder(self) -> None:
        self.assertIn("tokenizer-compat/*", MLX_SNAPSHOT_GLOBS)


if __name__ == "__main__":
    unittest.main()
