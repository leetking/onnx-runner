#!/usr/bin/env python3
"""CLI 功能性测试。

通过环境变量获取 runner 和 model 路径：
  ONNX_RUNNER_BIN   — onnx-runner 二进制路径
  ONNX_RUNNER_MODEL — 测试用 ONNX 模型路径

由 xmake test script-tests/* 调用，或手动执行：
  ONNX_RUNNER_BIN=./build/.../onnx-runner \
  ONNX_RUNNER_MODEL=models/gpt2/gpt2-lm-head-10.onnx \
  python3 tests/scripts/test_cli.py
"""

import json
import os
import subprocess
import tempfile
import unittest


RUNNER = os.environ.get("ONNX_RUNNER_BIN", "")
MODEL = os.environ.get("ONNX_RUNNER_MODEL", "")


def _run(args, timeout=120):
    """运行 onnx-runner，返回 CompletedProcess。"""
    return subprocess.run(args, capture_output=True, timeout=timeout)


def _require_runner():
    if not RUNNER or not os.path.isfile(RUNNER):
        raise unittest.SkipTest(f"ONNX_RUNNER_BIN not set or not found: {RUNNER!r}")


def _require_model():
    if not MODEL or not os.path.isfile(MODEL):
        raise unittest.SkipTest(f"ONNX_RUNNER_MODEL not set or not found: {MODEL!r}")


class TestCLI(unittest.TestCase):
    """onnx-runner CLI 功能性测试。"""

    def setUp(self):
        _require_runner()

    def test_info(self):
        """info 子命令正常退出。"""
        _require_model()
        result = _run([RUNNER, "info", MODEL])
        self.assertEqual(result.returncode, 0, result.stderr[:500])

    def test_infer_dummy(self):
        """普通推理（无 --input，使用 dummy 零值输入）正常退出。"""
        _require_model()
        result = _run([RUNNER, "infer", MODEL])
        self.assertEqual(result.returncode, 0, result.stderr[:500])

    def test_infer_implicit(self):
        """省略 infer 子命令，直接传 model 路径，隐式推理。"""
        _require_model()
        result = _run([RUNNER, MODEL])
        self.assertEqual(result.returncode, 0, result.stderr[:500])

    def test_infer_jsonl(self):
        """JSONL 输入推理正常退出。"""
        _require_model()
        jsonl = json.dumps({
            "name": "input1",
            "dtype": "int64",
            "shape": [1, 1, 3],
            "value": [15496, 11, 703],
        })
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(jsonl + "\n")
            path = f.name
        try:
            result = _run([RUNNER, "infer", MODEL, "-i", path])
            self.assertEqual(result.returncode, 0, result.stderr[:500])
        finally:
            os.unlink(path)

    def test_bench(self):
        """bench 子命令正常退出。"""
        _require_model()
        result = _run([RUNNER, "bench", MODEL, "-n", "2"], timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[:500])

    def test_missing_model(self):
        """不存在的模型路径应报错退出。"""
        result = _run([RUNNER, "infer", "/nonexistent/model.onnx"])
        self.assertNotEqual(result.returncode, 0)

    def test_backend_flag(self):
        """-b cpu 正常工作。"""
        _require_model()
        result = _run([RUNNER, "info", MODEL, "-b", "cpu"])
        self.assertEqual(result.returncode, 0, result.stderr[:500])


if __name__ == "__main__":
    unittest.main()
