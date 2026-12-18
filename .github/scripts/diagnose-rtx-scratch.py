import re
import subprocess
from pathlib import Path

backend = Path("cpp/src/torch_tensorrt/executorch/TensorRTBackend.cpp")
fixture = Path("tests/cpp/executorch/test_shared_scratch_backend.cpp")
backend_source = backend.read_text()
fixture_source = fixture.read_text()
target = "//tests/cpp/executorch:test_shared_scratch_backend"
flags = ["--compilation_mode=opt", "--config=linux", "--config=rtx"]
debugger = (
    "timeout 600 gdb --batch --return-child-result "
    "-ex 'set pagination off' -ex 'set print thread-events off' "
    "-ex run -ex 'info registers' -ex 'x/12i $pc-16' "
    "-ex 'info sharedlibrary' -ex bt --args"
)
install = "ctx->setDeviceMemoryV2(engine->private_scratch, engine->engine->getDeviceMemorySizeV2());"
diagnostic = """
      std::fprintf(stderr, "DIAGNOSTIC shared=%d batch=%d bound=%lld private=%p\\n",
          shared, batch, static_cast<long long>(engine.handle()->engine->getDeviceMemorySizeV2()),
          engine.handle()->private_scratch);
"""
affine = """bool add_scratch_free_net(nvinfer1::INetworkDefinition& network, nvinfer1::ITensor& input) {
  static const float two = 2.0f;
  static const float one = 1.0f;
  auto* scale = network.addConstant(nvinfer1::Dims3{1, 1, 1}, {nvinfer1::DataType::kFLOAT, &two, 1});
  auto* bias = network.addConstant(nvinfer1::Dims3{1, 1, 1}, {nvinfer1::DataType::kFLOAT, &one, 1});
  auto* product = network.addElementWise(input, *scale->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
  auto* sum = network.addElementWise(*product->getOutput(0), *bias->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
  sum->getOutput(0)->setName("output_0");
  network.markOutput(*sum->getOutput(0));
  return true;
}

"""
results = {}
try:
    for variant in (
        "baseline",
        "min-buffer",
        "no-specialization",
        "lazy",
        "no-infer",
        "update-first",
        "affine",
        "affine-original-install",
        "no-user-flag",
    ):
        print(f"::group::RTX scratch experiment: {variant}", flush=True)
        source = backend_source
        tests = fixture_source.replace(
            "      engine.use_batch(batch);",
            diagnostic + "      engine.use_batch(batch);",
            1,
        )
        if variant == "min-buffer":
            source = source.replace(
                "if (bytes > 0) {\n      const cudaError_t error = cudaMalloc(&handle.private_scratch, static_cast<size_t>(bytes));",
                "if (bytes >= 0) {\n      const cudaError_t error = cudaMalloc(&handle.private_scratch, static_cast<size_t>(std::max<int64_t>(bytes, 1)));",
            ).replace(
                install,
                "ctx->setDeviceMemoryV2(engine->private_scratch, std::max<int64_t>(engine->engine->getDeviceMemorySizeV2(), 1));",
            )
        elif variant in ("no-specialization", "lazy"):
            strategy = "kNONE" if variant == "no-specialization" else "kLAZY"
            source = source.replace(
                "DynamicShapesKernelSpecializationStrategy::kEAGER",
                "DynamicShapesKernelSpecializationStrategy::" + strategy,
            )
        elif variant == "no-infer":
            source = source.replace(
                "const int32_t n_unresolved = ctx->inferShapes(io_size, unresolved.data());",
                "const int32_t n_unresolved = 0;",
            )
        elif variant == "update-first":
            source = source.replace(
                install, "ctx->updateDeviceMemorySizeForShapes();\n    " + install
            )
        elif variant.startswith("affine"):
            tests = re.sub(
                r"bool add_scratch_free_net\(.*?(?=// Wraps a serialized)",
                affine,
                tests,
                flags=re.S,
            )
            tests = re.sub(
                r"        for \(int repeat = 0; repeat < 2;.*?\n        }",
                "        expected = 2.0f * expected + 1.0f;",
                tests,
                flags=re.S,
            )
            if variant == "affine-original-install":
                source = re.sub(
                    r"#ifdef TRT_MAJOR_RTX\n  else \{\n    // Dynamic shape binding.*?#endif\n",
                    "",
                    source,
                    flags=re.S,
                )
                needle = "return Error::MemoryAllocationFailed;\n      }\n    }\n  }\n#endif\n\n  return Error::Ok;"
                assert source.count(needle) == 1
                source = source.replace(
                    needle,
                    "return Error::MemoryAllocationFailed;\n      }\n      handle.exec_ctx->setDeviceMemoryV2(handle.private_scratch, bytes);\n    }\n  }\n#endif\n\n  return Error::Ok;",
                )
        elif variant == "no-user-flag":
            tests = tests.replace(
                "config->setFlag(nvinfer1::BuilderFlag::kREQUIRE_USER_ALLOCATION);", ""
            )
        backend.write_text(source)
        fixture.write_text(tests)
        subprocess.run(["bazel", "build", target, *flags], check=True)
        base = ["bazel", "run", target, *flags, "--run_under=" + debugger, "--"]
        focused = subprocess.run(
            base
            + [
                "--gtest_filter=*ADynamicPointwiseEngineRunsAcrossShapeChangesWithAndWithoutThePool"
            ]
        )
        results[variant] = {"focused": focused.returncode}
        if focused.returncode == 0 and variant != "no-user-flag":
            results[variant]["suite"] = subprocess.run(base).returncode
        print(f"EXPERIMENT RESULT {variant}: {results[variant]}", flush=True)
        print("::endgroup::", flush=True)
finally:
    backend.write_text(backend_source)
    fixture.write_text(fixture_source)
print(f"ALL RTX EXPERIMENT RESULTS: {results}", flush=True)
