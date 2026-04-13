#!/usr/bin/env python3
"""GPT-2 推理脚本：通过 onnx-runner serve 模式进行文本生成。

模型通过 --size 和 --quant 两个参数组合选择：
  --size small (默认)     gpt2 (117M params)
  --size medium           gpt2-medium (345M params)

  --quant fp32 (默认)     全精度
  --quant int8            INT8 量化
  --quant legacy          旧版 opset10 无 KV-Cache（仅 small）

用法:
    # 文本生成（默认 gpt2 fp32）
    python3 scripts/gpt2_server.py generate -t "Once upon a time"

    # 使用 gpt2-medium int8
    python3 scripts/gpt2_server.py generate -t "Once upon a time" --size medium --quant int8

    # 数值对比验证
    python3 scripts/gpt2_server.py verify -t "Hello, how are you?"

    # 性能对比
    python3 scripts/gpt2_server.py bench -t "Hello" -n 5

    # 使用 vulkan 后端
    python3 scripts/gpt2_server.py generate -t "Hello" -b vulkan
"""

import atexit
import os
import subprocess
import sys
import time
from optparse import OptionParser

import numpy as np
import tiktoken

import onnx
from onnx import numpy_helper, reference

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_pb2

# ---------------------------------------------------------------------------
# 默认路径与模型变体
# ---------------------------------------------------------------------------

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.path.join(_PROJECT_ROOT, "models/gpt2")
_DEFAULT_RUNNER = os.environ.get(
    "ONNX_RUNNER_BIN",
    os.path.join(_PROJECT_ROOT, "build/linux/x86_64/debug/onnx-runner"),
)

_VARIANTS = {
    # (size, quant) → filename
    ("small", "fp32"): "gpt2.onnx",
    ("small", "int8"): "gpt2-int8.onnx",
    ("small", "legacy"): "gpt2-lm-head-10.onnx",
    ("medium", "fp32"): "gpt2-medium.onnx",
    ("medium", "int8"): "gpt2-medium-int8.onnx",
}

_GPT2_EOS = 50256


def resolve_model_path(opts):
    """根据 --model 或 --size/--quant 确定模型路径。--model 优先。"""
    if opts.model:
        return opts.model
    key = (opts.size, opts.quant)
    if key not in _VARIANTS:
        raise SystemExit(f"Error: no model for --size {opts.size} --quant {opts.quant}")
    return os.path.join(_MODEL_DIR, _VARIANTS[key])


def model_label(opts):
    """返回模型的可读标签，如 'gpt2-medium int8'。"""
    if opts.model:
        return os.path.basename(opts.model)
    return f"gpt2-{opts.size} {opts.quant}" if opts.size != "small" else f"gpt2 {opts.quant}"


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def get_tokenizer():
    return tiktoken.get_encoding("gpt2")


# ---------------------------------------------------------------------------
# 构造 / 解析 ServeRequest / ServeResponse
# ---------------------------------------------------------------------------

def make_serve_request(token_ids, input_name="input_ids", input_ndim=2):
    """将 token_ids (list[int]) 打包为 ServeRequest 二进制。

    input_name: 模型输入名（"input_ids" for opset14, "input1" for opset10）
    input_ndim: 输入维度数（2 for opset14 [1, seq], 3 for opset10 [1, 1, seq]）
    """
    tp = onnx.TensorProto()
    tp.name = input_name
    if input_ndim == 2:
        tp.dims.extend([1, len(token_ids)])
    else:
        tp.dims.extend([1, 1, len(token_ids)])
    tp.data_type = onnx.TensorProto.INT64
    tp.int64_data.extend(token_ids)
    req = serve_pb2.ServeRequest()
    req.inputs.append(tp)
    return req.SerializeToString()


def parse_serve_response(data):
    """解析 ServeResponse, 返回 {name: np.ndarray} 字典。"""
    resp = serve_pb2.ServeResponse()
    resp.ParseFromString(data)
    return {tp.name: numpy_helper.to_array(tp) for tp in resp.outputs}


# ---------------------------------------------------------------------------
# 模型类型检测
# ---------------------------------------------------------------------------

def detect_model_type(model_path):
    """检测模型类型，返回 (input_name, input_ndim, has_kv_cache, logits_name)。"""
    model = onnx.load(model_path, load_external_data=False)
    input_names = [inp.name for inp in model.graph.input]
    output_names = [out.name for out in model.graph.output]

    if "input_ids" in input_names:
        # opset 14 风格，KV-Cache 模型
        has_kv = any(n.startswith("past_key_values.") for n in input_names)
        logits_name = "logits" if "logits" in output_names else output_names[0]
        return "input_ids", 2, has_kv, logits_name
    else:
        # opset 10 风格，无 KV-Cache
        return input_names[0], 3, False, output_names[0]


# ---------------------------------------------------------------------------
# onnx-runner serve 长连接
# ---------------------------------------------------------------------------

class ServeConnection:
    """管理 onnx-runner --serve 常驻进程的长连接。"""

    def __init__(self, model_path, verbose=2, log_file=None, backend="cpu"):
        cmd = [_DEFAULT_RUNNER, "serve", model_path]
        if backend != "cpu":
            cmd.extend(["-b", backend])
        if verbose != 2:
            cmd.extend(["-v", str(verbose)])
        if log_file:
            cmd.extend(["--log", log_file])

        if log_file:
            stderr_dest = subprocess.DEVNULL
        elif verbose > 2:
            stderr_dest = sys.stderr
        else:
            stderr_dest = subprocess.DEVNULL

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_dest,
        )

        # 检测模型类型
        self.input_name, self.input_ndim, self.has_kv_cache, self.logits_name = \
            detect_model_type(model_path)

    def infer(self, token_ids):
        """发送推理请求，返回 logits ndarray。"""
        payload = make_serve_request(token_ids, self.input_name, self.input_ndim)

        header = f"{len(payload)}\n".encode("ascii")
        self.proc.stdin.write(header + payload)
        self.proc.stdin.flush()

        length_line = self.proc.stdout.readline()
        if not length_line:
            raise RuntimeError("serve process closed stdout unexpectedly")
        payload_len = int(length_line.strip())

        response_bytes = self.proc.stdout.read(payload_len)
        if len(response_bytes) != payload_len:
            raise RuntimeError(
                f"expected {payload_len} bytes, got {len(response_bytes)}"
            )

        outputs = parse_serve_response(response_bytes)
        return outputs[self.logits_name]

    def close(self):
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write(b"0\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except BrokenPipeError:
            pass
        self.proc.wait(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


_CONNECTIONS = {}


def _get_connection(model_path, verbose=2, log_file=None, backend="cpu"):
    key = (model_path, backend)
    if key not in _CONNECTIONS:
        _CONNECTIONS[key] = ServeConnection(
            model_path, verbose=verbose, log_file=log_file, backend=backend,
        )
    return _CONNECTIONS[key]


def run_serve(model_path, token_ids, verbose=2, log_file=None, backend="cpu"):
    """通过长连接调用 onnx-runner --serve 进行一次前向推理。"""
    conn = _get_connection(model_path, verbose, log_file, backend)
    return conn.infer(token_ids)


def close_all_connections():
    for conn in _CONNECTIONS.values():
        conn.close()
    _CONNECTIONS.clear()


atexit.register(close_all_connections)


# ---------------------------------------------------------------------------
# onnx reference 推理
# ---------------------------------------------------------------------------

def load_reference_session(model_path):
    model = onnx.load(model_path)
    return reference.ReferenceEvaluator(model)


def run_reference(session, token_ids, input_name="input1", input_ndim=3):
    if input_ndim == 2:
        arr = np.array(token_ids, dtype=np.int64).reshape(1, len(token_ids))
    else:
        arr = np.array(token_ids, dtype=np.int64).reshape(1, 1, len(token_ids))
    outputs = session.run(None, {input_name: arr})
    return outputs[0]


# ---------------------------------------------------------------------------
# 子命令: verify
# ---------------------------------------------------------------------------

def cmd_verify(opts):
    enc = get_tokenizer()
    text = opts.text or "Hello, how are you?"
    token_ids = enc.encode(text)
    model_path = resolve_model_path(opts)

    print(f"Model:   {model_label(opts)}")
    print(f"Input:   {text!r}  tokens={token_ids}")

    t0 = time.monotonic()
    logits_serve = run_serve(model_path, token_ids,
                             verbose=opts.verbose, log_file=opts.log_file,
                             backend=opts.backend)
    t_serve = time.monotonic() - t0

    conn = _get_connection(model_path, backend=opts.backend)

    # reference 仅在非 KV-Cache 模型时使用（KV-Cache 模型的 reference 需要额外输入）
    if conn.has_kv_cache:
        print(f"  serve:     {t_serve:.3f}s  shape={logits_serve.shape}")
        print(f"  (reference comparison skipped for KV-Cache model)")
        last_logits = logits_serve[0, -1, :]
        top5 = np.argsort(last_logits)[::-1][:5]
        print(f"  Top-5:")
        for i, idx in enumerate(top5):
            token_text = enc.decode_bytes([idx]).decode("utf-8", errors="replace")
            print(f"    {i+1}. [{idx}] {token_text!r:>15s}  logit={last_logits[idx]:.4f}")
        return

    t0 = time.monotonic()
    ref_session = load_reference_session(model_path)
    logits_ref = run_reference(ref_session, token_ids, conn.input_name, conn.input_ndim)
    t_ref = time.monotonic() - t0

    last_serve = logits_serve[0, 0, -1, :]
    last_ref = logits_ref[0, 0, -1, :]
    diff = np.abs(last_serve - last_ref)

    top5_serve = np.argsort(last_serve)[::-1][:5]
    top5_ref = np.argsort(last_ref)[::-1][:5]
    match = (top5_serve == top5_ref).all()

    print(f"  serve:     {t_serve:.3f}s  shape={logits_serve.shape}")
    print(f"  reference: {t_ref:.3f}s  shape={logits_ref.shape}")
    print(f"  max diff:  {diff.max():.2e}  mean diff: {diff.mean():.2e}")
    print(f"  top-5 match: {'YES' if match else 'NO'}")

    if opts.verbose >= 3:
        print()
        for label, top5, logits in [("serve", top5_serve, last_serve),
                                     ("reference", top5_ref, last_ref)]:
            print(f"  Top-5 ({label}):")
            for i, idx in enumerate(top5):
                token_text = enc.decode_bytes([idx]).decode("utf-8", errors="replace")
                print(f"    {i+1}. [{idx}] {token_text!r:>15s}  logit={logits[idx]:.4f}")

        if logits_serve.shape == logits_ref.shape:
            full_diff = np.abs(logits_serve - logits_ref)
            print(f"\n  Full tensor: max={full_diff.max():.2e}  mean={full_diff.mean():.2e}")


# ---------------------------------------------------------------------------
# 子命令: generate
# ---------------------------------------------------------------------------

def greedy_next_token(logits_last):
    return int(np.argmax(logits_last))


def top_k_sample(logits_last, k=10, temperature=1.0):
    top_indices = np.argsort(logits_last)[::-1][:k]
    top_logits = logits_last[top_indices] / temperature
    top_logits -= top_logits.max()
    probs = np.exp(top_logits) / np.exp(top_logits).sum()
    return int(np.random.choice(top_indices, p=probs))


def _flush_utf8(buf):
    """尝试将 buf 中可解码的完整 UTF-8 前缀输出，返回剩余不完整字节。"""
    text = buf.decode("utf-8", errors="ignore")
    if not text:
        return buf
    consumed = len(text.encode("utf-8"))
    print(text, end="", flush=True)
    return buf[consumed:]


def generate_one(opts, model_path, token_ids, use_reference=False, ref_session=None):
    """执行一次完整的文本生成，返回最终 token 列表。"""
    enc = get_tokenizer()
    print(enc.decode(token_ids), end="", flush=True)

    conn = _get_connection(model_path, opts.verbose, opts.log_file, opts.backend)

    byte_buf = b""
    generated = 0
    t_start = time.monotonic()

    # 首次推理发完整 prompt
    send_ids = token_ids

    for _ in range(opts.max_length):
        if use_reference:
            logits = run_reference(ref_session, token_ids, conn.input_name, conn.input_ndim)
        else:
            logits = run_serve(model_path, send_ids,
                               verbose=opts.verbose, log_file=opts.log_file,
                               backend=opts.backend)

        # 取最后一个位置的 logits
        # KV-Cache: shape [1, seq_len, vocab] → [0, -1, :]
        # 无 Cache: shape [1, 1, seq_len, vocab] → [0, 0, -1, :]
        if logits.ndim == 3:
            last_logits = logits[0, -1, :]
        else:
            last_logits = logits[0, 0, -1, :]

        if opts.sampling == "greedy":
            next_token = greedy_next_token(last_logits)
        else:
            next_token = top_k_sample(last_logits, k=opts.top_k, temperature=opts.temperature)

        if next_token == _GPT2_EOS:
            break

        token_ids = token_ids + [next_token]
        generated += 1
        byte_buf += enc.decode_bytes([next_token])
        byte_buf = _flush_utf8(byte_buf)

        # KV-Cache 模型：后续只发新 token（C++ 端管理 cache）
        # 无 Cache 模型：每次发完整序列
        if conn.has_kv_cache:
            send_ids = [next_token]
        else:
            send_ids = token_ids

    if byte_buf:
        print(byte_buf.decode("utf-8", errors="replace"), end="", flush=True)
    print()

    elapsed = time.monotonic() - t_start
    if generated > 0:
        tok_per_sec = generated / elapsed
        ms_per_tok = elapsed / generated * 1000
        print(f"[{generated} tokens, {elapsed:.2f}s, {tok_per_sec:.2f} tok/s, {ms_per_tok:.1f} ms/tok]")

    return token_ids


def cmd_generate(opts):
    enc = get_tokenizer()
    model_path = resolve_model_path(opts)

    use_reference = opts.reference
    ref_session = None
    if use_reference:
        print("Loading onnx reference model...")
        ref_session = load_reference_session(model_path)
        print("Ready.\n")

    if opts.text:
        token_ids = enc.encode(opts.text)
        generate_one(opts, model_path, token_ids, use_reference, ref_session)
    else:
        print(f"Interactive mode ({model_label(opts)}, Ctrl+D to exit)")
        print("=" * 40)
        while True:
            try:
                text = input("\n> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text.strip():
                continue
            token_ids = enc.encode(text)
            generate_one(opts, model_path, token_ids, use_reference, ref_session)


# ---------------------------------------------------------------------------
# 子命令: bench
# ---------------------------------------------------------------------------

def cmd_bench(opts):
    enc = get_tokenizer()
    text = opts.text or "Hello"
    token_ids = enc.encode(text)
    model_path = resolve_model_path(opts)

    print(f"Model:   {os.path.basename(model_path)} ({opts.variant})")
    print(f"Input:   {text!r}  tokens={token_ids}  rounds={opts.rounds}")

    times_serve = []
    for i in range(opts.rounds):
        t0 = time.monotonic()
        run_serve(model_path, token_ids,
                  verbose=opts.verbose, log_file=opts.log_file,
                  backend=opts.backend)
        elapsed = time.monotonic() - t0
        times_serve.append(elapsed)

    print(f"  serve: mean={np.mean(times_serve):.3f}s  min={np.min(times_serve):.3f}s  max={np.max(times_serve):.3f}s")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_COMMANDS = {
    "verify": (cmd_verify, "数值对比验证 serve vs reference"),
    "generate": (cmd_generate, "自回归文本生成"),
    "bench": (cmd_bench, "性能对比"),
}


def make_parser():
    usage = (
        "%prog <command> [options]\n\n"
        "Commands:\n"
        "  verify     数值对比验证 serve vs reference\n"
        "  generate   自回归文本生成（无 -t 时进入交互模式）\n"
        "  bench      性能对比"
    )
    parser = OptionParser(usage=usage)

    parser.add_option("--size", default="small",
                      help="模型规模: small, medium [default: %default]")
    parser.add_option("--quant", default="fp32",
                      help="量化类型: fp32, int8, legacy [default: %default]")
    parser.add_option("-m", "--model", default=None,
                      help="手动指定模型路径（覆盖 --size/--quant）")
    parser.add_option("-t", "--text", default=None,
                      help="输入文本")
    parser.add_option("-b", "--backend", default="cpu",
                      help="onnx-runner 计算后端: cpu, vulkan [default: %default]")
    parser.add_option("--reference", action="store_true", default=False,
                      help="使用 onnx reference 实现替代 onnx-runner（仅 generate）")
    parser.add_option("-v", "--verbose", type="int", default=2,
                      help="onnx-runner 日志级别 (0=error, 1=warn, 2=info, 3=debug, 4=trace) [default: %default]")
    parser.add_option("--log", dest="log_file", default=None,
                      help="onnx-runner 日志写入文件")

    # generate
    parser.add_option("-l", "--max-length", type="int", default=50, dest="max_length",
                      help="最大生成 token 数 [default: %default]")
    parser.add_option("-s", "--sampling", default="top_k",
                      help="采样策略: greedy | top_k [default: %default]")
    parser.add_option("-k", "--top-k", type="int", default=10, dest="top_k",
                      help="top-k 采样的 k 值 [default: %default]")
    parser.add_option("--temperature", type="float", default=1.0,
                      help="采样温度 [default: %default]")

    # bench
    parser.add_option("-n", "--rounds", type="int", default=5,
                      help="benchmark 轮数 [default: %default]")

    return parser


def main():
    parser = make_parser()
    opts, args = parser.parse_args()

    if not args:
        parser.error("missing command: verify | generate | bench")
    command = args[0]
    if command not in _COMMANDS:
        parser.error(f"unknown command: {command!r} (choose from: {', '.join(_COMMANDS)})")

    if not opts.model and (opts.size, opts.quant) not in _VARIANTS:
        parser.error(f"no model for --size {opts.size} --quant {opts.quant} "
                     f"(available: {', '.join(f'{s} {q}' for s, q in _VARIANTS)})")

    handler, _ = _COMMANDS[command]
    handler(opts)


if __name__ == "__main__":
    main()
