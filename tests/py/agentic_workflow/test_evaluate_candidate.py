import importlib.util
import json
import subprocess
import sys
from pathlib import Path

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


def _run(tmp_path, *extra, name="result.json"):
    output = tmp_path / name
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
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
        ],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    result = json.loads(output.read_text())
    assert completed.returncode == (0 if result["status"] == "succeeded" else 1)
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
        result = {
            "environment": {"python": "/env/bin/python", "gpu": "GPU"},
            "samples": [{"sample_id": "main", "profile": "opt"}],
            "validation": {"atol": 1e-3, "rtol": 1e-3},
            "latency_ms": {
                "metric": "device",
                "benchmark_sample": "main",
                "seed": 0,
                "warmup": 20,
                "iterations": 100,
                "repeats": 3,
            },
        }
        ec.require_compatible_incumbent(result, result.copy())

        for field, changed in (
            ("environment", {"python": "/other/bin/python", "gpu": "GPU"}),
            ("samples", [{"sample_id": "other", "profile": "opt"}]),
        ):
            incumbent = {**result, field: changed}
            with pytest.raises(ValueError, match=field):
                ec.require_compatible_incumbent(result, incumbent)

        for field, changed in (
            ("metric", "wall"),
            ("benchmark_sample", "other"),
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

        incumbent = {**result, "validation": {"atol": 1e-2, "rtol": 1e-3}}
        with pytest.raises(ValueError, match="atol"):
            ec.require_compatible_incumbent(result, incumbent)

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

    def test_exported_program_factory(self, tmp_path):
        result = _run(
            tmp_path, "--model-kwargs", '{"exported": true}', "--skip-benchmark"
        )
        assert result["status"] == "succeeded", result["error"]
        assert "latency_ms" not in result

    def test_unknown_setting_is_a_compile_failure(self, tmp_path):
        result = _run(tmp_path, "--settings", '{"no_such_setting": 1}')
        assert result["failed_stage"] == "compile"
        assert "no_such_setting" in result["error"]["message"]

    def test_wrong_rewrite_is_rejected_against_original_model(self, tmp_path):
        result = _run(tmp_path, "--candidate", str(WRONG_CANDIDATE), "--skip-benchmark")
        assert result["failed_stage"] == "validation"
        assert not result["validation"]["passed"]
        assert result["validation"]["failed_outputs"]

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
        incumbent = _run(tmp_path, name="incumbent.json")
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

    def test_cudagraphs_candidate(self, tmp_path):
        result = _run(tmp_path, "--cudagraphs")
        assert result["status"] == "succeeded", result["error"]
        assert result["cudagraphs"]

    def test_save_validated_artifact(self, tmp_path):
        import torch_tensorrt

        artifact = tmp_path / "winner.pt2"
        result = _run(tmp_path, "--save-artifact", str(artifact))
        assert result["status"] == "succeeded", result["error"]
        assert artifact.is_file()
        assert result["artifact"] == {
            "path": str(artifact.resolve()),
            "format": "exported_program",
            "size_bytes": artifact.stat().st_size,
            "validated_before_save": True,
            "benchmarked_with_cudagraphs": False,
        }
        loaded = torch_tensorrt.load(str(artifact)).module()
        output = loaded(torch.randn(4, 16, device="cuda"))
        assert output.shape == (4, 16)
        assert output.isfinite().all()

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
