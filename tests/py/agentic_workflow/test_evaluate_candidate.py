import importlib.util
import json
import operator
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
SKILL = REPO / ".agents" / "skills" / "optimize-torch-tensorrt"
SCRIPT = SKILL / "scripts" / "evaluate_candidate.py"
TRITON_TEMPLATE = SKILL / "templates" / "triton_fusion_candidate.py"
HERE = Path(__file__).resolve().parent
FACTORIES = HERE / "_factories.py"
WRONG_CANDIDATE = HERE / "_wrong_candidate.py"
WRONG_MODEL_CANDIDATE = HERE / "_wrong_model_candidate.py"
DEFAULT_TIMING_CACHE = "/tmp/torch_tensorrt_engine_cache/timing_cache.bin"

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)


def _load_script():
    spec = importlib.util.spec_from_file_location("_evaluate_candidate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ec = _load_script()


def _arguments(output, *extra):
    return [
        "--model",
        f"{FACTORIES}:make_model",
        "--inputs",
        f"{FACTORIES}:make_inputs",
        "--warmup",
        "3",
        "--iterations",
        "10",
        "--output",
        str(output),
        *extra,
    ]


def _run(tmp_path, *extra, name="result.json", local=False):
    output = tmp_path / name
    arguments = _arguments(output, *extra)
    returncode = (
        ec.main(arguments)
        if local
        else subprocess.run(
            [sys.executable, str(SCRIPT), *arguments],
            capture_output=True,
            text=True,
            cwd=REPO,
        ).returncode
    )
    result = json.loads(output.read_text())
    assert returncode == (0 if result["status"] == "succeeded" else 1)
    return result


class TestHelpers:
    def test_compare_requires_improvement_beyond_noise(self):
        incumbent = {"median": 1.0, "spread": 0.01}
        faster = ec.compare({"median": 0.9, "spread": 0.01}, incumbent, 0.02)
        assert faster["exceeds_noise"]
        assert faster["noise_threshold"] == pytest.approx(0.02)

        within_noise = ec.compare({"median": 0.99, "spread": 0.01}, incumbent, 0.02)
        assert not within_noise["exceeds_noise"]

        noisy = ec.compare({"median": 0.9, "spread": 0.08}, incumbent, 0.02)
        assert noisy["noise_threshold"] == pytest.approx(0.16)
        assert not noisy["exceeds_noise"]

    def test_latency_summary_spread(self):
        summary = ec.latency_summary([1.0, 1.1, 0.9])
        assert summary["median"] == pytest.approx(1.0)
        assert summary["spread"] == pytest.approx(0.2)

    def test_incumbent_comparison_requires_matching_contract(self):
        from torch_tensorrt.verification import InputSample, benchmark

        model = torch.nn.Identity()

        def fingerprint(x):
            sample = InputSample(args=(x,), sample_id="main", profile="opt")
            return benchmark(
                model, model, sample, warmup=0, iterations=1
            ).preprocessing["input_fingerprint"]

        result = {
            "environment": {"python": "/env/bin/python", "gpu": "GPU"},
            "model_fingerprint": "original-model",
            "samples": [{"sample_id": "main", "profile": "opt"}],
            "validation": {"atol": 1e-3, "rtol": 1e-3},
            "latency_ms": {
                "metric": "device",
                "timing_target": "compiled_module",
                "benchmark_sample": "main",
                "input_fingerprint": fingerprint(torch.ones(1, 16)),
                "seed": 0,
                "warmup": 20,
                "iterations": 100,
                "repeats": 3,
            },
        }
        ec.require_compatible_incumbent(result, result.copy())

        for field, changed in (
            ("environment", {"python": "/other/bin/python", "gpu": "GPU"}),
            ("model_fingerprint", "different-model"),
            ("samples", [{"sample_id": "other", "profile": "opt"}]),
        ):
            incumbent = {**result, field: changed}
            with pytest.raises(ValueError, match=field):
                ec.require_compatible_incumbent(result, incumbent)

        for field, changed in (
            ("metric", "wall"),
            ("timing_target", "exported_program"),
            ("benchmark_sample", "other"),
            ("input_fingerprint", fingerprint(torch.ones(8, 16))),
            ("input_fingerprint", fingerprint(torch.zeros(1, 16))),
            ("seed", 1),
            ("warmup", 10),
            ("iterations", 10),
            ("repeats", 1),
        ):
            incumbent = {
                **result,
                "latency_ms": {**result["latency_ms"], field: changed},
            }
            with pytest.raises(ValueError, match=field):
                ec.require_compatible_incumbent(result, incumbent)

        old_latency = dict(result["latency_ms"])
        del old_latency["input_fingerprint"]
        with pytest.raises(ValueError, match="input_fingerprint"):
            ec.require_compatible_incumbent(
                result, {**result, "latency_ms": old_latency}
            )

        incumbent = {**result, "validation": {"atol": 1e-2, "rtol": 1e-3}}
        with pytest.raises(ValueError, match="atol"):
            ec.require_compatible_incumbent(result, incumbent)

        old_result = result.copy()
        del old_result["model_fingerprint"]
        with pytest.raises(ValueError, match="model_fingerprint"):
            ec.require_compatible_incumbent(result, old_result)

    def test_model_fingerprint_covers_factory_config_and_original_weights(self):
        spec = f"{FACTORIES}:make_model"
        model = torch.nn.Linear(4, 4)
        settings = {"a": 1, "b": 2}
        inputs = (torch.ones(1, 4),)
        program = torch.export.export(model, inputs)
        original = ec.model_fingerprint(spec, settings, program)
        assert ec.model_fingerprint(spec, {"b": 2, "a": 1}, program) == original
        assert ec.model_fingerprint(spec, {"a": 2, "b": 2}, program) != original
        assert (
            ec.model_fingerprint(f"{FACTORIES}:other_model", settings, program)
            != original
        )
        with torch.no_grad():
            model.weight.add_(1)
        assert (
            ec.model_fingerprint(spec, settings, torch.export.export(model, inputs))
            != original
        )

    def test_model_fingerprint_covers_nested_graphs_and_logical_state(self):
        class Branch(torch.nn.Module):
            def __init__(self, shift):
                super().__init__()
                self.shift = shift

            def forward(self, x, pred):
                return torch.cond(
                    pred,
                    lambda y: y + torch.tensor([1.0, 2.0, float(self.shift)]),
                    lambda y: y - 1,
                    (x,),
                )

        class Buffer(torch.nn.Module):
            def __init__(self, sliced):
                super().__init__()
                storage = torch.tensor([99.0, 1.0, 2.0, 3.0, 88.0])
                self.register_buffer(
                    "bias", storage[1:4] if sliced else torch.tensor([1.0, 2.0, 3.0])
                )

            def forward(self, x):
                return x + self.bias

        x = torch.ones(3)
        a, b = (torch.export.export(Branch(i), (x, torch.tensor(True))) for i in (1, 2))
        assert a.graph_module.code == b.graph_module.code
        assert ec.model_fingerprint("branch", {}, a) != ec.model_fingerprint(
            "branch", {}, b
        )
        a, b = (torch.export.export(Buffer(s), (x,)) for s in (True, False))
        assert ec.model_fingerprint("buffer", {}, a) == ec.model_fingerprint(
            "buffer", {}, b
        )

    def test_report_replacement_preserves_permissions(self, tmp_path):
        output = tmp_path / "result.json"
        output.touch(mode=0o600)
        ec.write_result(output, {"status": "succeeded"})
        assert output.stat().st_mode & 0o777 == 0o600

    @pytest.mark.parametrize("report_failure", [False, True])
    def test_publication_preserves_old_artifact_on_io_failure(
        self, tmp_path, monkeypatch, report_failure
    ):
        temporary = tmp_path / "staged.pt2"
        artifact = tmp_path / "winner.pt2"
        output = tmp_path / "result.json"
        temporary.write_bytes(b"new winner")
        artifact.write_bytes(b"old winner")
        monkeypatch.setattr(
            ec,
            "_evaluate",
            lambda *args: (
                {"status": "succeeded", "artifact": {"path": str(artifact)}},
                (temporary, artifact),
            ),
        )
        args = ec.parse_args(_arguments(output, "--save-artifact", str(artifact)))
        if report_failure:
            output.mkdir()
            with pytest.raises(IsADirectoryError):
                ec.evaluate(args, output=output)
        else:
            replace = ec.os.replace

            def fail_artifact_rename(source, destination):
                if destination == artifact:
                    raise PermissionError("cannot publish winner")
                replace(source, destination)

            monkeypatch.setattr(ec.os, "replace", fail_artifact_rename)
            result = ec.evaluate(args, output=output)
            assert result == json.loads(output.read_text())
            assert result["failed_stage"] == "artifact"
            assert "artifact" not in result
        assert artifact.read_bytes() == b"old winner"
        assert not list(tmp_path.glob(".evaluation-*"))

    def test_to_samples_accepts_common_input_shapes(self):
        from torch_tensorrt.verification import InputSample

        x = torch.zeros(2)
        assert ec.to_samples(x)[0].args == (x,)
        assert ec.to_samples((x, x))[0].args == (x, x)
        samples = [InputSample(args=(x,), sample_id="a")]
        assert ec.to_samples(samples) is samples
        assert ec.to_samples(samples[0]) == samples

    def test_json_arg_inline_and_file(self, tmp_path):
        path = tmp_path / "settings.json"
        path.write_text('{"optimization_level": 5}')
        assert ec._json_arg(f"@{path}") == {"optimization_level": 5}
        assert ec._json_arg('{"a": 1}') == {"a": 1}
        assert ec._json_arg(None) == {}
        with pytest.raises(ValueError):
            ec._json_arg("[1]")

    def test_environment_names_the_interpreter_and_versions(self):
        import torch_tensorrt

        env = ec.collect_environment()
        assert env["python"] == sys.executable
        assert env["torch"] == torch.__version__
        assert env["torch_tensorrt"] == torch_tensorrt.__version__
        json.dumps(env)

    def test_profile_iterations_must_be_positive(self, tmp_path):
        with pytest.raises(SystemExit):
            ec.parse_args(
                [
                    "--model",
                    f"{FACTORIES}:make_model",
                    "--inputs",
                    f"{FACTORIES}:make_inputs",
                    "--profile-iterations",
                    "0",
                    "--output",
                    str(tmp_path / "r.json"),
                ]
            )

    def test_saving_requires_benchmarking(self, tmp_path):
        with pytest.raises(SystemExit):
            ec.parse_args(
                [
                    "--model",
                    f"{FACTORIES}:make_model",
                    "--inputs",
                    f"{FACTORIES}:make_inputs",
                    "--skip-benchmark",
                    "--save-artifact",
                    str(tmp_path / "model.pt2"),
                    "--output",
                    str(tmp_path / "r.json"),
                ]
            )

    @pytest.mark.parametrize("aliased_option", ["--output", "--incumbent"])
    def test_artifact_does_not_overwrite_result_metadata(
        self, tmp_path, aliased_option
    ):
        path = str(tmp_path / "same.pt2")
        arguments = [
            "--model",
            f"{FACTORIES}:make_model",
            "--inputs",
            f"{FACTORIES}:make_inputs",
            "--save-artifact",
            path,
            "--output",
            str(tmp_path / "result.json"),
        ]
        if aliased_option == "--output":
            arguments[-1] = path
        else:
            arguments.extend(["--incumbent", path])
        with pytest.raises(SystemExit):
            ec.parse_args(arguments)

    def test_artifact_rejects_a_guard_literal_replaced_by_a_node(
        self, tmp_path, monkeypatch
    ):
        import torch_tensorrt

        class Guarded(torch.nn.Module):
            def forward(self, x):
                torch._check(x.shape[0] % 3 <= 1)
                return x + 1

        inputs = (torch.ones(4, 3),)
        source = torch.export.export(
            Guarded(),
            inputs,
            dynamic_shapes=({0: torch.export.Dim("batch", min=2, max=8)},),
            prefer_deferred_runtime_asserts_over_guards=True,
        )

        def transform(program):
            size = next(
                n
                for n in program.graph.nodes
                if n.target == torch.ops.aten.sym_size.int
            )
            check = next(n for n in program.graph.nodes if n.target is operator.le)
            assert check.args[1] == 1
            # Relax batch % 3 <= 1 to batch % 3 <= batch. The original sample
            # passes both checks, and the size node is at position 1.
            check.args = (check.args[0], size)
            program.graph_module.recompile()
            return program

        factories = {"source": lambda: source, "inputs": lambda: inputs}
        monkeypatch.setattr(ec, "load_factory", lambda name, _: factories[name])
        monkeypatch.setattr(
            ec,
            "_load_module",
            lambda *_: SimpleNamespace(transform_exported_program=transform),
        )
        monkeypatch.setattr(
            torch_tensorrt.dynamo,
            "compile_with_report",
            lambda *args, **kwargs: pytest.fail(
                "a changed guard must block compilation"
            ),
        )
        artifact = tmp_path / "winner.pt2"
        result = _run(
            tmp_path,
            "--model",
            "source",
            "--inputs",
            "inputs",
            "--candidate",
            str(tmp_path / "change_guard.py"),
            "--save-artifact",
            str(artifact),
            local=True,
        )
        assert result["failed_stage"] == "artifact"
        assert "candidate changed input constraints" in result["error"]["message"]
        assert not artifact.exists()

    def test_bad_factory_is_a_load_failure(self, tmp_path):
        args = ec.parse_args(
            [
                "--model",
                f"{FACTORIES}:missing",
                "--inputs",
                f"{FACTORIES}:make_inputs",
                "--output",
                str(tmp_path / "r.json"),
            ]
        )
        result = ec.evaluate(args)
        assert result["status"] == "failed"
        assert result["failed_stage"] == "load"

    def test_invalid_settings_still_write_a_failure_result(self, tmp_path):
        result = _run(tmp_path, "--settings", "[")
        assert result["status"] == "failed"
        assert result["failed_stage"] == "load"
        assert result["settings"] == {}
        assert result["error"]["type"] == "JSONDecodeError"

    def test_input_checks_ignore_internal_and_autocast_tensor_metadata(self):
        from torch_tensorrt.dynamo._exporter import (
            _contract_placeholders,
            _copy_input_checks,
            deployment_input_contract,
        )

        class WithCastsAndAutocast(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(4, 4))

            def forward(self, x):
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    h = (x.to(torch.float32) @ self.weight.to(torch.float32)).relu()
                    return h.to(torch.bfloat16)

        class ExplicitDtypeCandidate(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))

            def forward(self, x):
                return (x @ self.weight).relu()

        sample = (torch.ones(2, 4, dtype=torch.bfloat16),)
        source = torch.export.export(WithCastsAndAutocast().eval(), sample)
        candidate = torch.export.export(ExplicitDtypeCandidate().eval(), sample)
        wrong_dtype = torch.export.export(
            ExplicitDtypeCandidate().float().eval(), (torch.ones(2, 4),)
        )

        assert deployment_input_contract(source) == deployment_input_contract(candidate)
        assert deployment_input_contract(source) != deployment_input_contract(
            wrong_dtype
        )

        graph = torch.fx.Graph()
        placeholders = _contract_placeholders(source)
        _copy_input_checks(
            source,
            graph,
            {n: graph.placeholder(f"arg_{i}") for i, n in enumerate(placeholders)},
        )

        class NestedCheck(torch.nn.Module):
            def forward(self, flag, x):
                def true_fn(t):
                    torch._check(t.shape[0] % 2 == 0)
                    return t + 1

                def false_fn(t):
                    return t - 1

                return torch.cond(flag, true_fn, false_fn, (x,))

        nested = torch.export.export(
            NestedCheck(),
            (torch.tensor(True), torch.ones(4, 4)),
            dynamic_shapes=(None, {0: torch.export.Dim("batch", min=2, max=8)}),
            prefer_deferred_runtime_asserts_over_guards=True,
        )
        with pytest.raises(
            ValueError, match="Cannot preserve an input check inside a nested"
        ):
            deployment_input_contract(nested)

        class DataDependentCheck(torch.nn.Module):
            def forward(self, x):
                torch._assert_async((x.sum() > 0))
                return x + 1

        data_dep = torch.export.export(DataDependentCheck(), (torch.ones(4, 4),))
        with pytest.raises(ValueError, match="Cannot preserve the input check"):
            deployment_input_contract(data_dep)


@requires_cuda
class TestEvaluateGPU:
    def test_baseline_reports_graph_validation_and_latency(self, tmp_path):
        result = _run(
            tmp_path,
            "--settings",
            '{"min_block_size": 1}',
            "--inputs-kwargs",
            '{"samples": 2}',
        )
        assert result["status"] == "succeeded", result["error"]
        assert result["graph"]["tensorrt_partitions"] == 1
        assert result["graph"]["pytorch_operators"] == {}
        assert result["validation"]["passed"]
        assert result["validation"]["samples"] == 2
        assert len(result["latency_ms"]["repeat_medians"]) == 3
        assert result["latency_ms"]["timing_target"] == "compiled_module"
        assert result["latency_ms"]["input_fingerprint"]
        assert result["latency_ms"]["median"] > 0
        assert result["environment"]["python"] == sys.executable
        assert result["environment"]["gpu"]
        assert "profile" not in result

    def test_profile_reports_kernel_breakdown(self, tmp_path):
        result = _run(
            tmp_path,
            "--settings",
            '{"min_block_size": 1}',
            "--profile",
            "--profile-iterations",
            "5",
            "--profile-top",
            "3",
        )
        assert result["status"] == "succeeded", result["error"]
        profile = result["profile"]
        assert "error" not in profile, profile.get("error")
        assert profile["iterations"] == 5
        assert profile["kernel_ms_per_call"] > 0
        assert 0 < len(profile["top_kernels"]) <= 3
        assert profile["top_kernels"][0]["share"] > 0

    def test_profile_under_cudagraphs(self, tmp_path):
        result = _run(
            tmp_path,
            "--settings",
            '{"min_block_size": 1}',
            "--cudagraphs",
            "--profile",
            "--profile-iterations",
            "5",
        )
        assert result["status"] == "succeeded", result["error"]
        assert "error" not in result["profile"], result["profile"].get("error")
        assert result["profile"]["kernel_ms_per_call"] > 0

    def test_profile_with_skip_benchmark(self, tmp_path):
        result = _run(
            tmp_path,
            "--settings",
            '{"min_block_size": 1}',
            "--profile",
            "--skip-benchmark",
        )
        assert result["status"] == "succeeded", result["error"]
        assert "latency_ms" not in result
        assert result["profile"]["kernels_per_call"] > 0

    def test_unknown_setting_is_a_compile_failure(self, tmp_path):
        result = _run(tmp_path, "--settings", '{"no_such_setting": 1}')
        assert result["failed_stage"] == "compile"
        assert "no_such_setting" in result["error"]["message"]

    def test_wrong_rewrite_is_rejected_against_original_model(self, tmp_path):
        result = _run(tmp_path, "--candidate", str(WRONG_CANDIDATE), "--skip-benchmark")
        assert result["failed_stage"] == "validation"
        assert not result["validation"]["passed"]
        assert result["validation"]["failed_outputs"]

    @pytest.mark.parametrize("exported", [False, True])
    def test_exported_program_rewrite_cannot_mutate_reference_state(
        self, tmp_path, monkeypatch, exported
    ):
        class Weighted(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.ones(4, device="cuda"), requires_grad=False
                )
                self.register_buffer("bias", torch.ones(4, device="cuda"))
                self.offset = torch.ones(4, device="cuda")

            def forward(self, x):
                return x * self.weight + self.bias + self.offset

        inputs = (torch.ones(4, 4, device="cuda"),)
        model = Weighted().eval()
        source = torch.export.export(model, inputs) if exported else model

        def transform(program):
            program.state_dict["weight"].add_(1)
            program.state_dict["bias"].add_(1)
            program.constants["offset"].add_(1)
            return program

        factories = {"source": lambda: source, "inputs": lambda: inputs}
        monkeypatch.setattr(ec, "load_factory", lambda name, _: factories[name])
        monkeypatch.setattr(
            ec,
            "_load_module",
            lambda *_: SimpleNamespace(transform_exported_program=transform),
        )
        output, artifact = tmp_path / "result.json", tmp_path / "winner.pt2"
        code = ec.main(
            _arguments(
                output,
                "--model",
                "source",
                "--inputs",
                "inputs",
                "--candidate",
                str(tmp_path / "change_weights.py"),
                "--settings",
                '{"min_block_size": 1}',
                "--save-artifact",
                str(artifact),
            )
        )
        result = json.loads(output.read_text())
        assert code == 1, result
        assert result["failed_stage"] == "validation", result["error"]
        assert not result["validation"]["passed"]
        assert result["validation"]["max_abs_error"] == pytest.approx(3.0)
        assert not artifact.exists()

    def test_fresh_timing_cache_per_evaluation(self, tmp_path):
        result = _run(
            tmp_path, "--settings", '{"min_block_size": 1}', "--skip-benchmark"
        )
        assert result["status"] == "succeeded", result["error"]
        assert result["engines"]
        assert result["timing_cache"] == "fresh"
        used = result["effective_settings"]["timing_cache_path"]
        assert used != DEFAULT_TIMING_CACHE
        assert not Path(used).exists()

    def test_explicit_timing_cache_is_kept(self, tmp_path):
        cache = tmp_path / "shared" / "timing_cache.bin"
        result = _run(
            tmp_path,
            "--settings",
            json.dumps({"timing_cache_path": str(cache), "min_block_size": 1}),
            "--skip-benchmark",
        )
        assert result["status"] == "succeeded", result["error"]
        assert result["timing_cache"] == str(cache)
        assert cache.exists()

    def test_model_rewrite_never_touches_reference(self, tmp_path):
        result = _run(
            tmp_path, "--candidate", str(WRONG_MODEL_CANDIDATE), "--skip-benchmark"
        )
        assert result["failed_stage"] == "validation"
        assert not result["validation"]["passed"]

    def test_model_rewrite_can_benchmark_an_unexportable_reference(
        self, tmp_path, monkeypatch
    ):
        class Eager(torch.nn.Module):
            def forward(self, x):
                return x + 1 if x[0].item() > 0 else x - 1

        class Candidate(torch.nn.Module):
            def forward(self, x):
                return torch.where(x[0] > 0, x + 1, x - 1)

        factories = {
            "model": Eager,
            "inputs": lambda: (torch.ones(4, device="cuda"),),
        }
        monkeypatch.setattr(ec, "load_factory", lambda spec, _: factories[spec])
        monkeypatch.setattr(
            ec,
            "_load_module",
            lambda *_: SimpleNamespace(transform_model=lambda _: Candidate()),
        )
        args = (
            "--model",
            "model",
            "--inputs",
            "inputs",
            "--candidate",
            "rewrite.py",
            "--settings",
            '{"min_block_size": 1}',
        )
        result = _run(tmp_path, *args, local=True)
        assert result["status"] == "succeeded", result["error"]
        assert "latency_ms" in result and "model_fingerprint" not in result
        assert result["model_fingerprint_error"]

        artifact = tmp_path / "winner.pt2"
        result = _run(tmp_path, *args, "--save-artifact", str(artifact), local=True)
        assert result["failed_stage"] == "artifact"
        assert not artifact.exists()

    def test_model_rewrite_requires_module_factory(self, tmp_path):
        result = _run(
            tmp_path,
            "--model-kwargs",
            '{"exported": true}',
            "--candidate",
            str(WRONG_MODEL_CANDIDATE),
            "--skip-benchmark",
        )
        assert result["failed_stage"] == "candidate"
        assert "transform_model" in result["error"]["message"]

    def test_incumbent_comparison(self, tmp_path):
        incumbent = _run(
            tmp_path,
            "--save-artifact",
            str(tmp_path / "incumbent.pt2"),
            name="incumbent.json",
        )
        assert incumbent["status"] == "succeeded", incumbent["error"]
        artifact = tmp_path / "loser.pt2"
        result = _run(
            tmp_path,
            "--incumbent",
            str(tmp_path / "incumbent.json"),
            "--min-improvement",
            "10.0",
            "--save-artifact",
            str(artifact),
        )
        comparison = result["comparison"]
        assert comparison["incumbent_median_ms"] == incumbent["latency_ms"]["median"]
        assert comparison["noise_threshold"] >= 10.0
        assert not comparison["exceeds_noise"]
        assert result["failed_stage"] == "artifact"
        assert not artifact.exists()
        assert not list(tmp_path.glob(f".{artifact.name}.*"))

        result = _run(
            tmp_path,
            "--incumbent",
            str(tmp_path / "incumbent.json"),
            "--model-kwargs",
            '{"exported": true}',
            "--save-artifact",
            str(artifact),
        )
        assert result["validation"]["passed"]
        assert result["failed_stage"] == "benchmark"
        assert "model_fingerprint" in result["error"]["message"]
        assert "comparison" not in result
        assert not artifact.exists()

    @pytest.mark.parametrize("cudagraphs", [False, True])
    def test_save_validated_artifact(self, tmp_path, cudagraphs):
        import torch_tensorrt

        artifact = tmp_path / "winner.pt2"
        result = _run(
            tmp_path,
            "--save-artifact",
            str(artifact),
            *(("--cudagraphs",) if cudagraphs else ()),
        )
        assert result["status"] == "succeeded", result["error"]
        assert result["latency_ms"]["timing_target"] == "exported_program"
        assert artifact.is_file()
        assert result["artifact"] == {
            "path": str(artifact.resolve()),
            "format": "exported_program",
            "size_bytes": artifact.stat().st_size,
            "validated_before_save": True,
            "benchmarked_with_cudagraphs": cudagraphs,
        }
        loaded = torch_tensorrt.load(str(artifact)).module()
        output = loaded(torch.randn(4, 16, device="cuda"))
        assert output.shape == (4, 16)
        assert output.isfinite().all()

    def test_bad_reload_is_not_benchmarked_or_published(self, tmp_path, monkeypatch):
        import torch_tensorrt
        import torch_tensorrt.verification

        class Wrong(torch.nn.Module):
            def forward(self, x):
                return torch.zeros_like(x)

        artifact, output = tmp_path / "winner.pt2", tmp_path / "result.json"
        artifact.write_bytes(b"previous winner")

        def load_staged(path):
            assert Path(path) != artifact and Path(path).is_file()
            return SimpleNamespace(module=Wrong, constants={})

        def unexpected_benchmark(*args, **kwargs):
            pytest.fail("the failed deployment validation must skip benchmarking")

        monkeypatch.setattr(torch_tensorrt, "load", load_staged)
        monkeypatch.setattr(
            torch_tensorrt.verification, "benchmark", unexpected_benchmark
        )
        assert ec.main(_arguments(output, "--save-artifact", str(artifact))) == 1
        result = json.loads(output.read_text())
        assert result["failed_stage"] == "validation", result["error"]
        assert not result["validation"]["passed"]
        assert artifact.read_bytes() == b"previous winner"
        assert not list(tmp_path.glob(f".{artifact.name}.*"))

    def test_save_fully_compiled_dynamic_artifact(self, tmp_path):
        import torch_tensorrt

        artifact = tmp_path / "winner.pt2"
        result = _run(
            tmp_path,
            "--model-kwargs",
            '{"dynamic_batch": true}',
            "--inputs-kwargs",
            '{"batch": 1}',
            "--settings",
            '{"require_full_compilation": true, "min_block_size": 1}',
            "--save-artifact",
            str(artifact),
            local=True,
        )
        assert result["status"] == "succeeded", result["error"]

        # Recreate the original reference model using the evaluator's seed and kwargs.
        torch.manual_seed(0)
        factory = ec.load_factory(f"{FACTORIES}:make_model", "_test_artifact_factory")
        reference = factory(dynamic_batch=True).module()
        loaded = torch_tensorrt.load(str(artifact)).module()
        for batch in (1, 4, 8):
            x = torch.randn(batch, 16, device="cuda")
            torch.testing.assert_close(loaded(x), reference(x), atol=1e-3, rtol=1e-3)
        with pytest.raises((AssertionError, RuntimeError)):
            loaded(torch.randn(9, 16, device="cuda"))

    @pytest.mark.parametrize(
        ("names", "narrowed"),
        [(("rhs", "lhs"), False), (("lhs", "rhs"), True)],
    )
    def test_save_fully_compiled_candidate_uses_positional_bindings(
        self, tmp_path, monkeypatch, names, narrowed
    ):
        import torch_tensorrt
        from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

        class Difference(torch.nn.Module):
            def forward(self, lhs, rhs):
                return lhs - (rhs[:1] if narrowed else rhs)

        def make_inputs(batch):
            return (
                torch.full((batch, 4), 9.0, device="cuda"),
                torch.full((batch, 4), 2.0, device="cuda"),
            )

        batch = torch.export.Dim("batch", min=2, max=8)
        other = torch.export.Dim("other", min=2, max=8) if narrowed else batch
        source = torch.export.export(
            Difference(), make_inputs(4), dynamic_shapes=({0: batch}, {0: other})
        )
        factories = {"difference": lambda: source, "inputs": lambda: make_inputs(4)}
        monkeypatch.setattr(ec, "load_factory", lambda spec, _: factories[spec])

        candidate = tmp_path / "candidate.py"
        first, second = names
        other_arg = f"{second}[:1]" if narrowed else second
        candidate.write_text(f"""\
import torch

class Candidate(torch.nn.Module):
    def forward(self, {first}, {second}):
        return {first} - {other_arg}

def transform_exported_program(ep):
    args, kwargs = ep.example_inputs
    batch = torch.export.Dim("batch", min=2, max=8)
    return torch.export.export(
        Candidate(), args, kwargs, dynamic_shapes=({{0: batch}}, {{0: batch}})
    )
""")
        prepare = ec.prepare_artifact

        def check_bindings_and_save(module, *args):
            assert isinstance(module, TorchTensorRTModule)
            assert tuple(module.input_binding_names) == names
            return prepare(module, *args)

        monkeypatch.setattr(ec, "prepare_artifact", check_bindings_and_save)
        artifact = tmp_path / "winner.pt2"
        result = _run(
            tmp_path,
            "--model",
            "difference",
            "--inputs",
            "inputs",
            "--candidate",
            str(candidate),
            "--settings",
            '{"require_full_compilation": true, "min_block_size": 1}',
            "--save-artifact",
            str(artifact),
            local=True,
        )
        if narrowed:
            assert result["failed_stage"] == "artifact"
            assert "candidate changed input constraints" in result["error"]["message"]
            assert "latency_ms" not in result
            assert not artifact.exists()
            return
        assert result["status"] == "succeeded", result["error"]

        saved = torch_tensorrt.load(str(artifact))
        assert saved.graph_signature.user_inputs == ("lhs", "rhs")
        loaded = saved.module()
        reference = source.module()
        for size in (4, 8):
            args = make_inputs(size)
            torch.testing.assert_close(loaded(*args), reference(*args))
        with pytest.raises(
            (RuntimeError, AssertionError), match="Guard failed|Runtime assertion"
        ):
            loaded(make_inputs(4)[0], make_inputs(5)[1])

    def test_deployment_examples_do_not_serialize_input_storage(
        self, tmp_path, monkeypatch
    ):
        import zipfile

        import torch_tensorrt

        class AddOne(torch.nn.Module):
            def forward(self, x):
                return x + 1

        storage = torch.ones(2**20, device="cuda")
        sample = storage[:16].reshape(4, 4)
        batch = torch.export.Dim("batch", min=2, max=8)
        program = torch.export.export(AddOne(), (sample,), dynamic_shapes=({0: batch},))
        factories = {"model": lambda: program, "inputs": lambda: (sample,)}
        monkeypatch.setattr(ec, "load_factory", lambda spec, _: factories[spec])
        artifact = tmp_path / "winner.pt2"
        result = _run(
            tmp_path,
            "--model",
            "model",
            "--inputs",
            "inputs",
            "--settings",
            '{"require_full_compilation": true, "min_block_size": 1}',
            "--save-artifact",
            str(artifact),
            local=True,
        )
        assert result["status"] == "succeeded", result["error"]
        saved = torch_tensorrt.load(str(artifact))
        assert saved.example_inputs[0][0].device.type == "meta"
        with zipfile.ZipFile(artifact) as archive:
            samples = [i for i in archive.infolist() if "/sample_inputs/" in i.filename]
            assert samples and sum(i.file_size for i in samples) < 4096
        torch.testing.assert_close(saved.module()(sample), sample + 1)

    @pytest.mark.parametrize("rewrite", [False, True])
    def test_deployment_keeps_hybrid_graph_shape_guards(
        self, tmp_path, monkeypatch, rewrite
    ):
        import torch_tensorrt

        class Hybrid(torch.nn.Module):
            # FX may rename `input` when copying the compiler graph.
            def forward(self, input, y, z):
                return (input + 1).sin() + z, y + 1

        class Candidate(torch.nn.Module):
            def forward(self, y, x, z):
                return (y + 1).sin() + z, x + 1

        def inputs(*sizes):
            return tuple(torch.randn(n, 3, device="cuda") for n in sizes)

        args = inputs(4, 5, 4)
        first = torch.export.Dim("first", min=2, max=8)
        second = torch.export.Dim("second", min=3, max=9)
        shapes = ({0: first}, {0: second}, {0: first})
        source = torch.export.export(Hybrid(), args, dynamic_shapes=shapes)
        factories = {"model": lambda: source, "inputs": lambda: args}
        monkeypatch.setattr(ec, "load_factory", lambda spec, _: factories[spec])
        monkeypatch.setattr(
            ec,
            "_load_module",
            lambda *_: SimpleNamespace(
                transform_exported_program=lambda _: torch.export.export(
                    Candidate(), args, dynamic_shapes=shapes
                )
            ),
        )
        artifact = tmp_path / "winner.pt2"
        result = _run(
            tmp_path,
            "--model",
            "model",
            "--inputs",
            "inputs",
            "--settings",
            '{"min_block_size": 1, "torch_executed_ops": ["torch.ops.aten.sin.default"]}',
            "--save-artifact",
            str(artifact),
            *(("--candidate", "candidate.py") if rewrite else ()),
            local=True,
        )
        assert result["status"] == "succeeded", result["error"]
        assert result["engines"]
        assert result["graph"]["pytorch_operators"]["aten.sin.default"] == 1
        loaded = torch_tensorrt.load(str(artifact))
        assert loaded.graph_signature.user_inputs == ("input", "y", "z")
        module = loaded.module()
        legal = inputs(2, 9, 2)
        torch.testing.assert_close(module(*legal), source.module()(*legal))
        for sizes in ((9, 9, 9), (2, 10, 2), (2, 9, 3)):
            with pytest.raises((RuntimeError, AssertionError), match="Guard failed"):
                module(*inputs(*sizes))

    @pytest.mark.parametrize(
        ("case", "samples", "bad", "message"),
        [
            (
                "sum",
                [(3, 4, 7), (2, 5, 7)],
                (3, 4, 8),
                "Guard failed|Runtime assertion",
            ),
            ("divisible", [(6,), (9,)], (4,), "Runtime assertion failed"),
            ("twice", [(4, 2), (16, 8)], (12, 5), "Guard failed|Runtime assertion"),
            ("constant", [()], None, None),
        ],
    )
    def test_save_fully_compiled_input_contract(
        self, tmp_path, monkeypatch, case, samples, bad, message
    ):
        import torch_tensorrt

        artifact = tmp_path / "winner.pt2"
        if case == "divisible":
            from torch_tensorrt.dynamo.lowering.passes.remove_assert_nodes import (
                apply_remove_assert_nodes,
            )

            compile_with_report = torch_tensorrt.dynamo.compile_with_report

            def compile_after_removing_asserts(program, **kwargs):
                # Lowering may erase asserts in place. The artifact must use
                # the snapshot taken before compiler passes touch the graph.
                assert apply_remove_assert_nodes(program.graph_module)
                program.graph_module.graph.eliminate_dead_code()
                program.graph_module.recompile()
                return compile_with_report(program, **kwargs)

            monkeypatch.setattr(
                torch_tensorrt.dynamo,
                "compile_with_report",
                compile_after_removing_asserts,
            )
        model_spec = f"{FACTORIES}:make_input_contract_model"
        inputs_spec = f"{FACTORIES}:make_input_contract_inputs"
        result = _run(
            tmp_path,
            "--model",
            model_spec,
            "--model-kwargs",
            json.dumps({"case": case}),
            "--inputs",
            inputs_spec,
            "--inputs-kwargs",
            json.dumps({"sizes": samples[0]}),
            "--settings",
            '{"require_full_compilation": true, "min_block_size": 1}',
            "--save-artifact",
            str(artifact),
            local=True,
        )
        assert result["status"] == "succeeded", result["error"]

        if case == "constant":
            assert result["latency_ms"]["metric"] == "device"
        loaded = torch_tensorrt.load(str(artifact)).module()
        source = ec.load_factory(model_spec, "_contract_model")(case)
        reference = source if case == "constant" else source.module()
        make_args = ec.load_factory(inputs_spec, "_contract_inputs")
        for sizes in samples:
            args = make_args(sizes)
            torch.testing.assert_close(loaded(*args), reference(*args))
        if bad is not None:
            bad_args = make_args(bad)
            for model in (reference, loaded):
                with pytest.raises((RuntimeError, AssertionError), match=message):
                    model(*bad_args)

    def test_triton_template_metadata_matches_noncontiguous_eager_output(self):
        pytest.importorskip("triton")
        spec = importlib.util.spec_from_file_location(
            "_triton_stride_template", TRITON_TEMPLATE
        )
        assert spec is not None and spec.loader is not None
        candidate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(candidate)

        x = torch.randn(3, 5, device="cuda").t()
        expected = torch.relu(x) * 2.0 + 1.0
        actual = candidate._eager(x)
        assert not x.is_contiguous()
        assert candidate._meta(x).stride() == actual.stride()
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected)
        torch.library.opcheck(candidate.FUSED_OP, (x,))

    def test_triton_fusion_template_lands_in_engine(self, tmp_path):
        pytest.importorskip("triton")
        result = _run(
            tmp_path,
            "--settings",
            '{"min_block_size": 1}',
            "--candidate",
            str(TRITON_TEMPLATE),
            "--skip-benchmark",
        )
        assert result["status"] == "succeeded", result["error"]
        operators = result["graph"]["tensorrt_operators"]
        assert "agent_candidate.relu_scale_shift_v1.default" in operators
        assert "aten.relu.default" not in operators
        assert result["graph"]["pytorch_operators"] == {}
        assert result["validation"]["passed"]

    def test_save_artifact_with_autocast_and_intermediate_dtype_casts(
        self, tmp_path, monkeypatch
    ):
        import torch_tensorrt

        class AutocastWithCasts(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(16, 16, device="cuda")

            def forward(self, x):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y = self.linear(x).relu() + self.linear.weight.to(torch.bfloat16)[0]
                    return y.to(torch.float32)

        class ExplicitCandidate(torch.nn.Module):
            def __init__(self, linear):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    linear.weight.detach().to(torch.bfloat16)
                )
                self.bias = torch.nn.Parameter(linear.bias.detach().to(torch.bfloat16))

            def forward(self, x):
                y = torch.nn.functional.linear(x, self.weight, self.bias).relu()
                return (y + self.weight[0]).to(torch.float32)

        model = AutocastWithCasts().eval()
        sample = (torch.randn(4, 16, device="cuda", dtype=torch.bfloat16),)
        factories = {"model": lambda: model, "inputs": lambda: sample}
        monkeypatch.setattr(ec, "load_factory", lambda spec, _: factories[spec])
        monkeypatch.setattr(
            ec,
            "_load_module",
            lambda *_: SimpleNamespace(
                transform_model=lambda m: ExplicitCandidate(m.linear).eval()
            ),
        )

        x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
        expected = model(x)
        loaded = None
        for name, extra in (
            ("baseline.pt2", ()),
            ("candidate.pt2", ("--candidate", "explicit_bf16.py")),
        ):
            artifact = tmp_path / name
            result = _run(
                tmp_path,
                "--model",
                "model",
                "--inputs",
                "inputs",
                "--atol",
                "2e-2",
                "--rtol",
                "2e-2",
                "--warmup",
                "1",
                "--iterations",
                "2",
                "--repeats",
                "1",
                "--settings",
                '{"min_block_size": 1}',
                "--save-artifact",
                str(artifact),
                *extra,
                name=f"{name}.json",
                local=True,
            )
            assert result["status"] == "succeeded", result["error"]
            loaded = torch_tensorrt.load(str(artifact)).module()
            torch.testing.assert_close(loaded(x), expected, atol=2e-2, rtol=2e-2)

        from torch_tensorrt.verification._execution import _isolated_module

        assert loaded is not None
        isolated = _isolated_module(loaded)
        assert isolated is not loaded
        loaded_engines = [
            v
            for v in loaded.__dict__.values()
            if isinstance(v, torch.ScriptObject) and hasattr(v, "disable_profiling")
        ]
        isolated_engines = [
            v
            for v in isolated.__dict__.values()
            if isinstance(v, torch.ScriptObject) and hasattr(v, "disable_profiling")
        ]
        assert loaded_engines and [id(e) for e in isolated_engines] == [
            id(e) for e in loaded_engines
        ]

    def test_hybrid_cudagraphs_validation_and_benchmark(self, tmp_path, monkeypatch):
        class Hybrid(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(16, 16, device="cuda")

            def forward(self, x):
                return self.linear(x).sin() + 1.0

        model = Hybrid().eval()
        sample = (torch.randn(4, 16, device="cuda"),)
        factories = {"model": lambda: model, "inputs": lambda: sample}
        monkeypatch.setattr(ec, "load_factory", lambda spec, _: factories[spec])

        result = _run(
            tmp_path,
            "--model",
            "model",
            "--inputs",
            "inputs",
            "--warmup",
            "1",
            "--iterations",
            "2",
            "--repeats",
            "1",
            "--settings",
            '{"min_block_size": 1, "torch_executed_ops": ["torch.ops.aten.sin.default"]}',
            "--cudagraphs",
            "--profile",
            "--profile-iterations",
            "5",
            local=True,
        )
        assert result["status"] == "succeeded", result["error"]
        assert result["graph"]["pytorch_operators"]["aten.sin.default"] == 1
        assert result["validation"]["passed"]
        assert result["latency_ms"]["median"] > 0
        assert "error" not in result["profile"], result["profile"].get("error")

    def test_cpu_backed_mutation_guard_uses_gpu_digest_without_cloning_weights(self):
        from torch_tensorrt.verification import InputSample, VerificationError
        from torch_tensorrt.verification._execution import (
            _ModuleStateBaseline,
            _prepare,
        )

        dim = 4096  # 4096 x 4096 float32 = 64 MiB (> 16 MiB _CPU_EXACT_BYTES_LIMIT)
        weight_bytes = dim * dim * 4

        class LargeLinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(dim, dim, bias=False, device="cuda")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.linear(x)

        torch.cuda.empty_cache()
        model = LargeLinear().eval()
        sample = InputSample(args=(torch.randn(2, dim, device="cuda"),))

        baseline_alloc = torch.cuda.memory_allocated()
        baseline = _ModuleStateBaseline(model)
        assert any(digest is not None for _, _, digest in baseline.storages.values())
        _, guard = _prepare(model, sample, 0, baseline)
        assert not guard._owns_baseline
        assert torch.cuda.memory_allocated() - baseline_alloc < 4 * 1024 * 1024
        guard.check()

        raw_view = torch.empty(0, dtype=torch.uint8, device="cuda").set_(
            model.linear.weight.untyped_storage(), 0, (weight_bytes,), (1,)
        )
        raw_view[-1] ^= 1
        try:
            # Shared baseline checks run exact=False (_gpu_bytes_digest), and final
            # baseline.check(exact=True) verifies exact chunked CPU bytes.
            with pytest.raises(VerificationError, match="stateless"):
                guard.check()
            with pytest.raises(VerificationError, match="stateless"):
                baseline.check(exact=True)
        finally:
            raw_view[-1] ^= 1
        guard.check()
        baseline.check(exact=True)

    def test_evaluate_offloads_idle_reference_weights_and_times_reference_once(
        self, tmp_path, monkeypatch
    ):
        import torch_tensorrt.verification
        from torch_tensorrt.verification import benchmark, validate

        dim = 4096  # 64 MiB weight storage
        weight_bytes = dim * dim * 4

        class LargeLinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(dim, dim, bias=False, device="cuda")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.linear(x)

        torch.cuda.empty_cache()
        model = LargeLinear().eval()
        sample_tensor = torch.randn(2, dim, device="cuda")

        observed_verify_peaks: list[int] = []
        seen_time_reference: list[bool] = []
        transform_live_bytes: list[int] = []

        def tracked_validate(ref, comp, samples, **kwargs):
            torch.cuda.reset_peak_memory_stats()
            out = validate(ref, comp, samples, **kwargs)
            observed_verify_peaks.append(torch.cuda.max_memory_allocated())
            return out

        def tracked_benchmark(ref, comp, inp, **kwargs):
            seen_time_reference.append(kwargs.get("time_reference", True))
            torch.cuda.reset_peak_memory_stats()
            out = benchmark(ref, comp, inp, **kwargs)
            observed_verify_peaks.append(torch.cuda.max_memory_allocated())
            return out

        def tracked_transform_model(m):
            transform_live_bytes.append(torch.cuda.memory_allocated())
            return m

        monkeypatch.setattr(torch_tensorrt.verification, "validate", tracked_validate)
        monkeypatch.setattr(torch_tensorrt.verification, "benchmark", tracked_benchmark)
        factories = {"model": lambda: model, "inputs": lambda: (sample_tensor,)}
        monkeypatch.setattr(ec, "load_factory", lambda spec, _: factories[spec])
        monkeypatch.setattr(
            ec,
            "_load_module",
            lambda *_: SimpleNamespace(transform_model=tracked_transform_model),
        )
        result = _run(
            tmp_path,
            "--model",
            "model",
            "--inputs",
            "inputs",
            "--candidate",
            "noop_transform.py",
            "--warmup",
            "2",
            "--iterations",
            "5",
            "--repeats",
            "2",
            "--settings",
            '{"min_block_size": 1, "offload_module_to_cpu": true}',
            local=True,
        )
        assert result["status"] == "succeeded", result["error"]
        assert transform_live_bytes and transform_live_bytes[0] < int(
            1.5 * weight_bytes
        )
        assert seen_time_reference == [True, False]
        assert len(result["latency_ms"]["repeat_medians"]) == 2
        assert len(result["reference_latency_ms"]["repeat_medians"]) == 1
        assert observed_verify_peaks
        for peak in observed_verify_peaks:
            assert peak < int(
                1.5 * weight_bytes
            ), f"expected < {int(1.5 * weight_bytes)} B verification peak, got {peak} B"
        assert model.linear.weight.untyped_storage().nbytes() == weight_bytes
        assert model(sample_tensor).shape == (2, dim)

    def test_offload_reference_skips_non_resizable_dlpack_storage(self):
        import copy
        from contextlib import ExitStack

        from torch_tensorrt.verification import InputSample

        backing = torch.ones(16, device="cuda")
        dlpack_view = torch.from_dlpack(backing)
        assert not dlpack_view.untyped_storage().resizable()

        class ExternalBufferModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(16, device="cuda"))
                self.register_buffer("ext", dlpack_view)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.weight + self.ext

        ext_model = ExternalBufferModel().eval()
        with ExitStack() as stack:
            ec._offload_reference(
                ext_model, [InputSample(args=(torch.ones(16, device="cuda"),))], stack
            )
            assert ext_model.weight.untyped_storage().nbytes() == 0
            assert ext_model.ext.untyped_storage().nbytes() == dlpack_view.nbytes
            copied = copy.deepcopy(ext_model)
            assert torch.equal(
                copied(torch.ones(16, device="cuda")),
                torch.full((16,), 3.0, device="cuda"),
            )
        assert ext_model.weight.untyped_storage().nbytes() > 0
