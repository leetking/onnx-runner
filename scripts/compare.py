#!/usr/bin/env python3
"""对比 onnx-runner 和 onnxruntime 的推理精度。

用法：
    python scripts/compare.py --model models/mnist-8.onnx --runner ./build/linux/x86_64/debug/onnx-runner

工作流程：
    1. 用 onnxruntime 推理，得到参考输出
    2. 通过 --serve 协议将相同输入发给 onnx-runner
    3. 逐元素比较两者输出（np.allclose）
"""

import argparse
import os
import subprocess
import sys
import time

import numpy as np
import onnx
# onnxruntime 依赖 glibc 2.28+，centos 环境下 glibc 为 2.17 太老了
import onnxruntime as ort
from onnx import numpy_helper, TensorProto

# 将 scripts/ 加入 sys.path 以 import 生成的 serve_pb2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_pb2 import ServeRequest, ServeResponse


def make_dummy_inputs(model_path):
    """根据模型 input 定义构造 dummy 输入。"""
    model = onnx.load(model_path)
    inputs = {}
    initializer_names = {init.name for init in model.graph.initializer}
    for inp in model.graph.input:
        name = inp.name
        if name in initializer_names:
            continue

        shape = []
        for dim in inp.type.tensor_type.shape.dim:
            if dim.dim_value > 0:
                shape.append(dim.dim_value)
            else:
                shape.append(1)

        elem_type = inp.type.tensor_type.elem_type
        dtype_map = {
            TensorProto.FLOAT: np.float32,
            TensorProto.INT32: np.int32,
            TensorProto.INT64: np.int64,
            TensorProto.DOUBLE: np.float64,
            TensorProto.UINT8: np.uint8,
            TensorProto.INT8: np.int8,
            TensorProto.BOOL: np.bool_,
        }
        dtype = dtype_map.get(elem_type, np.float32)
        inputs[name] = np.random.randn(*shape).astype(dtype)

    return inputs


def run_onnxruntime(model_path, inputs):
    """用 onnxruntime 推理。"""
    sess = ort.InferenceSession(model_path)
    output_names = [o.name for o in sess.get_outputs()]
    results = sess.run(output_names, inputs)
    return dict(zip(output_names, results))


def encode_inputs(inputs):
    """将 numpy 输入编码为 ServeRequest protobuf 二进制。"""
    request = ServeRequest()
    for name, arr in inputs.items():
        tp = numpy_helper.from_array(arr, name=name)
        request.inputs.append(tp)
    return request.SerializeToString()


def decode_outputs(data):
    """从 ServeResponse protobuf 二进制解码输出。"""
    response = ServeResponse()
    response.ParseFromString(data)
    outputs = {}
    for tp in response.outputs:
        outputs[tp.name] = numpy_helper.to_array(tp)
    return outputs


def run_onnx_runner(runner_path, model_path, inputs, backend="cpu"):
    """通过 --serve 协议调用 onnx-runner。"""
    cmd = [runner_path, "--model", model_path, "--backend", backend, "--serve"]
    input_data = encode_inputs(inputs)

    proc = subprocess.run(
        cmd,
        input=input_data,
        capture_output=True,
        timeout=300,
    )

    if proc.returncode != 0:
        print("onnx-runner stderr:", file=sys.stderr)
        print(proc.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        raise RuntimeError(f"onnx-runner exited with code {proc.returncode}")

    return decode_outputs(proc.stdout)


def compare_outputs(ref, test, atol=1e-5, rtol=1e-5):
    """逐元素对比两组输出。"""
    all_pass = True
    for name in ref:
        if name not in test:
            print(f"  MISS  {name}: not in onnx-runner output")
            all_pass = False
            continue

        r = ref[name]
        t = test[name]

        if r.shape != t.shape:
            print(f"  FAIL  {name}: shape mismatch {r.shape} vs {t.shape}")
            all_pass = False
            continue

        if np.allclose(r, t, atol=atol, rtol=rtol):
            max_diff = np.max(np.abs(r - t))
            print(f"  PASS  {name}: shape={r.shape} max_diff={max_diff:.2e}")
        else:
            diff = np.abs(r - t)
            max_diff = np.max(diff)
            mean_diff = np.mean(diff)
            print(f"  FAIL  {name}: shape={r.shape} max_diff={max_diff:.2e} mean_diff={mean_diff:.2e}")
            all_pass = False

    return all_pass


def main():
    parser = argparse.ArgumentParser(description="对比 onnx-runner 与 onnxruntime 的推理精度")
    parser.add_argument("--model", required=True, help="ONNX 模型路径")
    parser.add_argument("--runner", required=True, help="onnx-runner 可执行文件路径")
    parser.add_argument("--backend", default="cpu", help="onnx-runner 后端 (cpu/omp/vulkan)")
    parser.add_argument("--atol", type=float, default=1e-5, help="绝对误差阈值")
    parser.add_argument("--rtol", type=float, default=1e-5, help="相对误差阈值")
    args = parser.parse_args()

    print(f"Model:   {args.model}")
    print(f"Runner:  {args.runner}")
    print(f"Backend: {args.backend}")
    print()

    inputs = make_dummy_inputs(args.model)
    print(f"Inputs ({len(inputs)}):")
    for name, arr in inputs.items():
        print(f"  {name}: shape={arr.shape} dtype={arr.dtype}")
    print()

    print("Running onnxruntime ...")
    t0 = time.perf_counter()
    ref_outputs = run_onnxruntime(args.model, inputs)
    ort_time = time.perf_counter() - t0
    print(f"  Done in {ort_time:.3f}s, {len(ref_outputs)} outputs")
    print()

    print(f"Running onnx-runner ({args.backend}) ...")
    t0 = time.perf_counter()
    test_outputs = run_onnx_runner(args.runner, args.model, inputs, args.backend)
    runner_time = time.perf_counter() - t0
    print(f"  Done in {runner_time:.3f}s, {len(test_outputs)} outputs")
    print()

    print(f"Comparing (atol={args.atol}, rtol={args.rtol}):")
    all_pass = compare_outputs(ref_outputs, test_outputs, args.atol, args.rtol)
    print()

    if all_pass:
        print("Result: ALL PASS")
    else:
        print("Result: SOME FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
