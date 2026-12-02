"""CPU tests; no TensorRT installation or model download required."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from moe_ep_a2a_wrapper import RefMoE, _Qwen3ExpertSlice, md, shard_moe_block
from moe_kernel_lab.candidate import load, seal, write_json
from moe_kernel_lab.harness import oracle, read_workload, verify_function
from moe_kernel_lab.measure import compare_output, decide, summarize
from moe_kernel_lab.packed import Activation, PackedExperts, install_packed_experts
from moe_kernel_lab.tune import run_process, tune, worker


@pytest.fixture
def candidate(tmp_path):
    source = tmp_path / "input.cu"
    source.write_text("// test artifact; never executed\n")
    manifest = tmp_path / "candidate.json"
    seal(source, manifest)
    return manifest


def test_artifact_identity_and_tamper(candidate):
    original = load(candidate)
    spec = json.loads(candidate.read_text())
    source = candidate.parent / spec["source"]
    seal(source, candidate.parent / "fp32.json", "float32")
    assert original.identity != load(candidate.parent / "fp32.json").identity
    source.write_text("changed source")
    with pytest.raises(ValueError, match="hash mismatch"):
        load(candidate)


def test_manifest_cannot_escape_directory(candidate):
    spec = json.loads(candidate.read_text())
    spec["source"] = "../somewhere.cu"
    write_json(candidate, spec)
    with pytest.raises(ValueError, match="beside"):
        load(candidate)


@pytest.mark.parametrize("block", [0, 33, True, 2048])
def test_bad_launch_rejected(candidate, block):
    with pytest.raises(ValueError, match="block_size"):
        seal(candidate, candidate, block_size=block)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_packed_matches_separate_expert_mlps(fused, dtype):
    torch.manual_seed(41)
    reference = RefMoE(11, 13, 3, 2).to(dtype).eval()
    experts = reference.experts
    if fused:
        experts = nn.ModuleList(
            [
                _Qwen3ExpertSlice(
                    torch.cat([e.gate_proj.weight, e.up_proj.weight]),
                    e.down_proj.weight,
                    nn.SiLU(),
                )
                for e in experts
            ]
        )
    packed = PackedExperts.from_experts(experts)
    x = torch.randn(3, 7, 11, dtype=dtype)
    with torch.no_grad():
        expected = torch.stack([e(x[i]) for i, e in enumerate(reference.experts)])
        actual = packed(x)
        torch.testing.assert_close(actual, expected)
        exported = torch.export.export(packed, (x,))
        torch.testing.assert_close(exported.module()(x), expected)


def test_pack_rejects_non_silu_and_bias():
    experts = RefMoE(4, 8, 2, 1).experts
    experts[0].act = nn.ReLU()
    with pytest.raises(ValueError, match="SiLU"):
        PackedExperts.from_experts(experts)
    experts[0].act = nn.SiLU()
    experts[0].gate_proj = nn.Linear(4, 8, bias=True)
    with pytest.raises(ValueError, match="bias"):
        PackedExperts.from_experts(experts)


def test_dropless_skew_and_packed_ep(monkeypatch):
    monkeypatch.setattr(md, "all_to_all", lambda x, *a, **kw: x)
    monkeypatch.setattr(md, "all_gather", lambda x, *a, **kw: x)
    torch.manual_seed(3)
    reference = RefMoE(8, 12, 8, 2).eval()
    reference.gate.weight.data.zero_()  # every token selects the same experts
    x = torch.randn(1, 16, 8)
    wrapped = shard_moe_block(reference, 1, 0)
    packed = install_packed_experts(shard_moe_block(reference, 1, 0))
    dropping = shard_moe_block(reference, 1, 0, capacity_factor=1.25)
    assert len(packed.local_experts) == 0
    with torch.no_grad():
        expected = reference(x)
        torch.testing.assert_close(wrapped(x)[0], expected)
        torch.testing.assert_close(packed(x)[0], expected)
        assert not torch.allclose(dropping(x)[0], expected)


def test_shard_fused_qwen_layout(monkeypatch):
    monkeypatch.setattr(md, "all_to_all", lambda x, *a, **kw: x)
    monkeypatch.setattr(md, "all_gather", lambda x, *a, **kw: x)
    reference = RefMoE(7, 9, 4, 2).eval()
    fused = nn.Module()
    fused.num_experts = 4
    fused.config = SimpleNamespace(num_experts_per_tok=2, norm_topk_prob=True)
    fused.act_fn = nn.SiLU()
    fused.gate_up_proj = nn.Parameter(
        torch.stack(
            [
                torch.cat([e.gate_proj.weight, e.up_proj.weight])
                for e in reference.experts
            ]
        )
    )
    fused.down_proj = nn.Parameter(
        torch.stack([e.down_proj.weight for e in reference.experts])
    )
    block = nn.Module()
    block.gate, block.experts = reference.gate, fused
    x = torch.randn(1, 3, 7)
    with torch.no_grad():
        actual = install_packed_experts(shard_moe_block(block, 1, 0))(x)[0]
        torch.testing.assert_close(actual, reference(x))


def test_activation_contract():
    x = torch.randn(2, 3, 2, 5)
    torch.testing.assert_close(Activation()(x), oracle(x))
    with pytest.raises(AssertionError, match="rank four"):
        Activation()(x[0])
    with pytest.raises(AssertionError, match="contiguous"):
        Activation()(x.transpose(0, 1))
    with pytest.raises(AssertionError, match="dtype mismatch"):
        Activation(lambda x: x, torch.float16)(x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_probability_router_preserves_scores(monkeypatch, dtype):
    monkeypatch.setattr(md, "all_to_all", lambda x, *a, **kw: x)
    monkeypatch.setattr(md, "all_gather", lambda x, *a, **kw: x)
    torch.manual_seed(7)
    reference = RefMoE(8, 12, 4, 2).to(dtype).eval()
    reference.gate.weight.data.mul_(5)

    class Router(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = reference.gate
            self.top_k = 2
            self.norm_topk_prob = True

        def forward(self, value):
            probabilities = torch.softmax(self.gate(value), dim=-1, dtype=torch.float32)
            scores, indices = probabilities.topk(self.top_k, dim=-1)
            return probabilities, scores / scores.sum(-1, keepdim=True), indices

    wrapped = install_packed_experts(shard_moe_block(reference, 1, 0))
    wrapped.gate = Router()
    x = torch.randn(1, 7, 8, dtype=dtype)
    with torch.no_grad():
        actual = wrapped(x)[0]
        expected = reference(x)
        assert compare_output(actual, expected, 0.03, 0.003)[0]
        exported = torch.export.export(wrapped, (x,))
        torch.testing.assert_close(exported.module()(x)[0], actual)


def test_fused_metadata_can_live_only_on_router():
    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 4
            self.gate_up_proj = nn.Parameter(torch.randn(4, 24, 8))
            self.down_proj = nn.Parameter(torch.randn(4, 8, 12))
            self.act_fn = nn.SiLU()

    block = nn.Module()
    block.experts = Experts()  # deliberately no .config
    block.gate = nn.Linear(8, 4, bias=False)
    block.gate.top_k = 2
    block.gate.norm_topk_prob = True
    wrapped = shard_moe_block(block, 2, 1)
    assert wrapped.top_k == 2
    torch.testing.assert_close(
        wrapped.local_experts[0].gate_up_proj, block.experts.gate_up_proj[2]
    )


def test_small_outputs_do_not_hide_zero_candidate():
    reference = torch.full((1, 4, 8), 1e-5)
    actual = torch.zeros_like(reference)
    assert torch.allclose(actual, reference, atol=1e-2)
    assert not compare_output(actual, reference, 1e-2, 1e-2)[0]


@pytest.mark.parametrize("failure", ["wrong_value", "mutation", "dtype", "nan"])
def test_verifier_rejects_broken_candidates(failure):
    x = torch.ones(2, 3, 2, 5)

    def broken(value):
        result = oracle(value)
        if failure == "wrong_value":
            return torch.zeros_like(result)
        if failure == "mutation":
            value.zero_()
        if failure == "dtype":
            return result.double()
        if failure == "nan":
            return result * float("nan")
        return result

    with pytest.raises(AssertionError):
        verify_function(broken, x, oracle(x))


def test_acceptance_uses_strongest_baseline_and_tail_latency():
    timings = {
        name: summarize(samples)
        for name, samples in {
            "loop": [10.0] * 20,
            "packed": [5.0] * 20,
            "candidate": [6.0] * 20,
        }.items()
    }
    result = decide(timings, ["loop", "packed"], "candidate")
    assert result["best_baseline"] == "packed"
    assert not result["performance_pass"]
    timings["candidate"] = summarize([4.0] * 17 + [9.0] * 3)
    assert not decide(timings, ["packed"], "candidate")["performance_pass"]
    timings["candidate"] = summarize([4.0] * 20)
    assert decide(timings, ["packed"], "candidate")["performance_pass"]


def test_workload_validation(tmp_path):
    path = tmp_path / "workload.json"
    write_json(
        path,
        dict(
            schema=1,
            dtype="bfloat16",
            experts_per_rank=2,
            rows=3,
            hidden=5,
            intermediate=7,
        ),
    )
    assert read_workload(path)["rows"] == 3
    spec = json.loads(path.read_text())
    spec["rows"] = 0
    write_json(path, spec)
    with pytest.raises(ValueError, match="rows"):
        read_workload(path)


def test_subprocess_timeout(tmp_path):
    with pytest.raises(TimeoutError):
        run_process(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            tmp_path,
            tmp_path / "log",
            0.1,
        )


def test_worker_rejects_missing_cuda_and_clears_stale_report(candidate, tmp_path):
    if torch.cuda.is_available():
        pytest.skip("this test exercises the CPU-only worker failure path")
    workload = tmp_path / "workload.json"
    write_json(
        workload,
        dict(
            schema=1,
            dtype="bfloat16",
            experts_per_rank=2,
            rows=3,
            hidden=5,
            intermediate=7,
        ),
    )
    report = tmp_path / "report.json"
    write_json(report, dict(status="verified", deployment_accepted=True))
    result = worker(candidate, workload, report, tmp_path / "worker.log", timeout=30)
    assert result["status"] == "rejected"
    assert "CUDA GPU required" in result["detail"]["error"]
    assert json.loads(report.read_text())["deployment_accepted"] is False


def test_agent_failures_cannot_shortlist(tmp_path):
    workload = tmp_path / "workload.json"
    write_json(
        workload,
        dict(
            schema=1,
            dtype="float32",
            experts_per_rank=2,
            rows=3,
            hidden=5,
            intermediate=7,
        ),
    )
    # An external agent process that fails. This tests orchestration, not a GPU measurement.
    result = tune(
        workload,
        tmp_path / "run",
        [sys.executable, "-c", "import sys; sys.exit(2)", "{task}"],
        attempts=2,
    )
    assert not result["shortlist"]
    assert not result["deployment_accepted"]
    assert all(x["result"]["status"] == "rejected" for x in result["attempts"])
    assert (
        len(
            json.loads((tmp_path / "run/attempt-001/task.json").read_text())[
                "previous_attempts"
            ]
        )
        == 1
    )


def test_two_rank_gloo_export_and_numerics(tmp_path):
    script = Path(__file__).with_name("distributed_check.py")
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "rendezvous")],
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_backend_is_bound_to_candidate_identity(candidate):
    original = load(candidate)
    spec = json.loads(candidate.read_text())
    cutile_path = candidate.parent / "cutile.json"
    cutile = seal(candidate.parent / spec["source"], cutile_path, backend="cutile")
    assert cutile.identity != original.identity
    assert cutile.backend == "cutile"
    assert Path(cutile.source_path).suffix == ".py"
    spec["backend"] = "cutile"
    write_json(candidate, spec)
    with pytest.raises(ValueError, match="ABI"):
        load(candidate)


def test_original_cuda_manifests_remain_supported(candidate):
    identity = load(candidate).identity
    spec = json.loads(candidate.read_text())
    del spec["backend"]
    write_json(candidate, spec)
    assert load(candidate).identity == identity


def test_unknown_backend_rejected(candidate):
    with pytest.raises(ValueError, match="backend"):
        seal(candidate, candidate, backend="invalid")
