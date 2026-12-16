"""Unit tests for Global Performance Tuning route parsing and accuracy metrics."""

from __future__ import annotations

import copy
import errno
import gc
import json
import os
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import torch
from torch_tensorrt.dynamo._settings import CompilationSettings, settings_are_compatible
from torch_tensorrt.dynamo.tuning.accuracy import (
    accuracy_failed,
    compute_tensor_loss,
    loss_cos,
    loss_l0,
    loss_l1,
    loss_l2,
    loss_linf,
)
from torch_tensorrt.dynamo.tuning.routes import (
    BuildRouteKnobDatabase,
    BuildRouteSequence,
    expand_build_routes,
    expand_routes_mixed,
    expand_routes_mixed_fast,
    identify_positive_knobs,
    resolve_tuning_expression,
)
from torch_tensorrt.dynamo.tuning.sweeper import (
    should_run_tuning,
    validate_tuning_options,
)


class _TrialExecutorMock(mock.Mock):
    def __call__(self, *args, **kwargs):
        # In-process children must not leave mmap-backed tensors in mock call history.
        # A real child releases its mappings when it exits.
        return super().__call__(*copy.deepcopy(args), **copy.deepcopy(kwargs))


def _run_trial_in_process(target, args):
    try:
        target(*args)
    finally:
        # FX modules contain cycles, and the Dynamo pytest session disables GC.
        # Release child-local mappings before the parent removes its workspace.
        gc.collect()


def _sample_knob_db_json() -> str:
    return json.dumps(
        {
            "tuner_version": "test-1.0",
            "tuner_options": [
                {
                    "option": "-slice_fusion",
                    "allowed_values": "-slice_fusion=[on|off]",
                    "default_value": "on",
                    "help": "slice fusion",
                },
                {
                    "option": "-copy_ppg",
                    "allowed_values": "-copy_ppg=[on|off]",
                    "default_value": "on",
                    "help": "copy ppg",
                },
                {
                    "option": "-kgen:codegen:cuda_tile",
                    "allowed_values": "-kgen:codegen:cuda_tile=[0|1|2|3]",
                    "default_value": "1",
                    "help": "cuda tile",
                },
                {
                    "option": "-peep:max",
                    "allowed_values": "int32_t",
                    "default_value": "4",
                    "help": "unbounded int32 knob",
                },
                {
                    "option": "-cask_fusion:num_tactics",
                    "allowed_values": "-cask_fusion:num_tactics=[1|2|...]",
                    "default_value": "1",
                    "help": "open-ended range knob",
                },
            ],
        }
    )


class TestBuildRouteParsing(unittest.TestCase):
    def setUp(self) -> None:
        self.db = BuildRouteKnobDatabase()
        assert self.db.load_from_json(_sample_knob_db_json())

    def test_full_expansion_two_binary(self) -> None:
        exprs, routes = expand_build_routes(
            "-slice_fusion=[on|off] -copy_ppg=[on|off]", "full", self.db
        )
        self.assertEqual(len(exprs), 2)
        self.assertEqual(
            routes,
            [
                "-slice_fusion=on -copy_ppg=on",
                "-slice_fusion=on -copy_ppg=off",
                "-slice_fusion=off -copy_ppg=on",
                "-slice_fusion=off -copy_ppg=off",
            ],
        )

    def test_fast_expansion_linear_right_to_left_and_true_default_baseline(
        self,
    ) -> None:
        exprs, routes = expand_build_routes(
            "-slice_fusion=[on|off] -copy_ppg=[on|off] -kgen:codegen:cuda_tile=[0|2|3]",
            "fast",
            self.db,
        )
        self.assertEqual(len(exprs), 3)
        # Matching trtexec FastSearch:
        # - baseline uses TRT default (cuda_tile=1) even when omitted from [0|2|3]
        # - variable knobs are scanned right-to-left, values left-to-right
        self.assertEqual(
            routes,
            [
                "-slice_fusion=on -copy_ppg=on -kgen:codegen:cuda_tile=1",
                "-slice_fusion=on -copy_ppg=on -kgen:codegen:cuda_tile=0",
                "-slice_fusion=on -copy_ppg=on -kgen:codegen:cuda_tile=2",
                "-slice_fusion=on -copy_ppg=on -kgen:codegen:cuda_tile=3",
                "-slice_fusion=on -copy_ppg=off -kgen:codegen:cuda_tile=1",
                "-slice_fusion=off -copy_ppg=on -kgen:codegen:cuda_tile=1",
            ],
        )

    def test_parser_matches_trtexec_validation_rules(self) -> None:
        # Unbounded knobs accept fixed values (except literal 'int32_t') and reject brackets.
        exprs, routes = expand_build_routes(
            "-peep:max=8 -cask_fusion:num_tactics=10 -slice_fusion=[on|off]",
            "fast",
            self.db,
        )
        self.assertEqual(len(exprs), 3)
        self.assertEqual(
            routes,
            [
                "-peep:max=8 -cask_fusion:num_tactics=10 -slice_fusion=on",
                "-peep:max=8 -cask_fusion:num_tactics=10 -slice_fusion=off",
            ],
        )
        invalid_cases = (
            ("-peep:max=int32_t", "Unbounded expression 'int32_t' not allowed"),
            ("-peep:max=[1|2]", "Knob has unbounded values"),
            ("-cask_fusion:num_tactics=[1|2]", "Knob has unbounded values"),
            ("-peep:max=[]", "Empty value list"),
            ("-slice_fusion=[ ]", "Empty value list"),
            ("-slice_fusion=[on|off|off]", "Duplicate value 'off'"),
            ("-slice_fusion=[1...3]", "Unbounded expression not allowed"),
            ("-slice_fusion=prefix[on]", "unexpected content before"),
            ("-slice_fusion=[on]extra", "unexpected content after"),
            ("-slice_fusion=[on", "Invalid value for knob"),
        )
        for expr, pattern in invalid_cases:
            with self.subTest(expr=expr):
                with self.assertRaisesRegex(ValueError, pattern):
                    expand_build_routes(expr, "fast", self.db)

    def test_dry_run_rejects_two_phase_searches(self) -> None:
        import inspect

        from torch_tensorrt.dynamo._compiler import compile as dynamo_compile

        expression = "-slice_fusion=[on|off]"
        self.assertEqual(CompilationSettings().tuning_search, "mixed-fast")
        self.assertEqual(
            inspect.signature(dynamo_compile).parameters["tuning_search"].default,
            "mixed-fast",
        )
        # Default tuning_search is "mixed-fast", so dry_run without explicit search must fail.
        with self.assertRaisesRegex(ValueError, "tuning_search='mixed-fast'"):
            validate_tuning_options(
                CompilationSettings(
                    tune_build_routes=expression,
                    tuning_dry_run=True,
                )
            )
        for search in ("mixed", "mixed-fast"):
            with self.subTest(search=search):
                with self.assertRaisesRegex(ValueError, f"tuning_search='{search}'"):
                    expand_build_routes(expression, search, self.db, dry_run=True)
                with self.assertRaisesRegex(ValueError, f"tuning_search='{search}'"):
                    validate_tuning_options(
                        CompilationSettings(
                            tune_build_routes=expression,
                            tuning_search=search,
                            tuning_dry_run=True,
                        )
                    )

    def test_unknown_knob(self) -> None:
        with self.assertRaises(ValueError):
            expand_build_routes("-not_a_real_knob=[on|off]", "fast", self.db)

    def test_fixed_and_variable(self) -> None:
        exprs, routes = expand_build_routes(
            "-slice_fusion=off -copy_ppg=[on|off]", "full", self.db
        )
        self.assertEqual(len(routes), 2)
        self.assertTrue(all(r.startswith("-slice_fusion=off") for r in routes))

    def test_identify_positive_knobs_single_positive_skips_mixed_phase2(self) -> None:
        exprs, routes = expand_build_routes(
            "-slice_fusion=[on|off] -copy_ppg=[on|off]", "fast", self.db
        )
        self.assertEqual(
            routes,
            [
                "-slice_fusion=on -copy_ppg=on",
                "-slice_fusion=on -copy_ppg=off",
                "-slice_fusion=off -copy_ppg=on",
            ],
        )
        # iter 1 (copy_ppg=off) slower, iter 2 (slice_fusion=off) faster -> [0]
        gpu_times = [10.0, 11.0, 5.0]
        positive = identify_positive_knobs(exprs, gpu_times, self.db)
        self.assertEqual(positive, [0])
        # Matching trtexec MixedSearch: < 2 positive knobs produces 0 phase-2 routes.
        self.assertEqual(expand_routes_mixed(exprs, self.db, positive), [])

    def test_identify_positive_knobs_two_positives_and_top_10_cap(self) -> None:
        exprs, routes = expand_build_routes(
            "-slice_fusion=[on|off] -copy_ppg=[on|off]", "fast", self.db
        )
        self.assertEqual(len(routes), 3)
        # iter 1 is copy_ppg=off (5.0), iter 2 is slice_fusion=off (3.0)
        gpu_times = [10.0, 5.0, 3.0]
        positive = identify_positive_knobs(exprs, gpu_times, self.db)
        self.assertEqual(positive, [0, 1])
        self.assertEqual(
            expand_routes_mixed(exprs, self.db, positive),
            [
                "-slice_fusion=on -copy_ppg=on",
                "-slice_fusion=on -copy_ppg=off",
                "-slice_fusion=off -copy_ppg=on",
                "-slice_fusion=off -copy_ppg=off",
            ],
        )

        # Verify top-10 positive knob cap in MixedSearch:
        db11 = BuildRouteKnobDatabase()
        self.assertTrue(
            db11.load_from_json(
                json.dumps(
                    {
                        "tuner_options": [
                            {
                                "option": f"-k{i}",
                                "allowed_values": "[on|off]",
                                "default_value": "on",
                            }
                            for i in range(11)
                        ]
                    }
                )
            )
        )
        expr11 = " ".join(f"-k{i}=[on|off]" for i in range(11))
        exprs11, _ = expand_build_routes(expr11, "mixed", db11)
        # Fast order is right-to-left: k10..k0. Give k0 the smallest speedup (9.9 vs 10.0).
        times11 = [10.0] + [8.0 + (10 - j) * 0.1 for j in range(10)] + [9.9]
        pos11 = identify_positive_knobs(exprs11, times11, db11)
        self.assertEqual(len(pos11), 10)
        self.assertNotIn(0, pos11)
        mixed11 = expand_routes_mixed(exprs11, db11, pos11)
        self.assertEqual(len(mixed11), 1024)
        self.assertTrue(all(r.startswith("-k0=on ") for r in mixed11))

    def test_mixed_fast_combines_only_each_knobs_best_value_and_tie_breaks(
        self,
    ) -> None:
        expression = (
            "-slice_fusion=[on|off] -copy_ppg=[on|off] -kgen:codegen:cuda_tile=[0|2|3]"
        )
        exprs, phase1 = expand_build_routes(expression, "mixed-fast", self.db)
        _, fast = expand_build_routes(expression, "fast", self.db)
        self.assertEqual(phase1, fast)
        # Baseline (cuda_tile=1) + cuda_tile={0,2,3} + copy_ppg=off + slice_fusion=off = 6
        self.assertEqual(len(phase1), 6)
        # Phase 1 order: baseline, tile=0 (9.5), tile=2 (9.0), tile=3 (7.0), copy=off (8.0), slice=off (9.0)
        # Ranked by (best_gpu_time, knob_index, best_value):
        #   1) knob 2 (cuda_tile=3, 7.0)
        #   2) knob 1 (copy_ppg=off, 8.0)
        #   3) knob 0 (slice_fusion=off, 9.0)
        self.assertEqual(
            expand_routes_mixed_fast(exprs, self.db, [10.0, 9.5, 9.0, 7.0, 8.0, 9.0]),
            [
                "-slice_fusion=off -copy_ppg=off -kgen:codegen:cuda_tile=3",
                "-slice_fusion=on -copy_ppg=off -kgen:codegen:cuda_tile=3",
                "-slice_fusion=off -copy_ppg=on -kgen:codegen:cuda_tile=3",
                "-slice_fusion=off -copy_ppg=off -kgen:codegen:cuda_tile=1",
            ],
        )
        # Exact tie-break check matching trtexec selectTopPositiveKnobs:
        # all improving variants tied at 8.0 -> within cuda_tile chooses '0' (< '2'),
        # across knobs chooses knob 0, knob 1, knob 2 (left-to-right knob index!).
        exprs_tie, _ = expand_build_routes(
            "-slice_fusion=[on|off] -copy_ppg=[on|off] -kgen:codegen:cuda_tile=[0|1|2]",
            "mixed-fast",
            self.db,
        )
        self.assertEqual(
            expand_routes_mixed_fast(exprs_tie, self.db, [10.0, 8.0, 8.0, 8.0, 8.0]),
            [
                "-slice_fusion=off -copy_ppg=off -kgen:codegen:cuda_tile=0",
                "-slice_fusion=off -copy_ppg=off -kgen:codegen:cuda_tile=1",
                "-slice_fusion=off -copy_ppg=on -kgen:codegen:cuda_tile=0",
                "-slice_fusion=on -copy_ppg=off -kgen:codegen:cuda_tile=0",
            ],
        )

    def test_mixed_fast_caps_phase_two_at_120_new_routes(self) -> None:
        self.assertTrue(
            self.db.load_from_json(
                json.dumps(
                    {
                        "tuner_options": [
                            {
                                "option": f"-knob{i}",
                                "allowed_values": "[on|off]",
                                "default_value": "on",
                            }
                            for i in range(9)
                        ]
                    }
                )
            )
        )
        expression = " ".join(f"-knob{i}=[on|off]" for i in range(8)) + " -knob8=off"
        exprs, phase1 = expand_build_routes(expression, "mixed-fast", self.db)
        # Fast order is knob7, knob6, ..., knob0. Give knob0 (last in fast) worst time 9.0.
        phase2 = expand_routes_mixed_fast(
            exprs, self.db, [10.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        )
        self.assertEqual(len(phase2), 120)
        self.assertEqual(len(set(phase2)), 120)
        self.assertFalse(set(phase1).intersection(phase2))
        self.assertTrue(all(r.startswith("-knob0=on ") for r in phase2))
        self.assertTrue(all(r.endswith(" -knob8=off") for r in phase2))

    def test_mixed_fast_ignores_invalid_timings_and_baseline_ties(self) -> None:
        exprs, _ = expand_build_routes(
            "-slice_fusion=[on|off] -copy_ppg=[on|off] -kgen:codegen:cuda_tile=[0|1|2]",
            "mixed-fast",
            self.db,
        )
        for baseline in (None, 0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(baseline=baseline):
                self.assertEqual(
                    expand_routes_mixed_fast(
                        exprs, self.db, [baseline, 5.0, 4.0, 3.0, 2.0]
                    ),
                    [],
                )
        # Zero/negative/non-finite/non-improving timings are ignored; at most one knob
        # strictly beats baseline -> no phase-2 combination.
        self.assertEqual(
            expand_routes_mixed_fast(exprs, self.db, [10.0, 0.0, -2.0, 10.0, 5.0]),
            [],
        )

    def test_lazy_route_sequence_indexing_slicing_and_huge_search_spaces(self) -> None:
        expression = (
            "-slice_fusion=[on|off] -copy_ppg=[on|off] -kgen:codegen:cuda_tile=[0|2|3]"
        )
        exprs, fast_routes = expand_build_routes(expression, "fast", self.db)
        _, full_routes = expand_build_routes(expression, "full", self.db)
        mixed_routes = expand_routes_mixed(exprs, self.db, [0, 1, 2])
        mixed_fast_routes = expand_routes_mixed_fast(
            exprs, self.db, [10.0, 9.5, 9.0, 7.0, 8.0, 9.0]
        )

        for seq in (fast_routes, full_routes, mixed_routes, mixed_fast_routes):
            self.assertIsInstance(seq, BuildRouteSequence)
            self.assertNotIsInstance(seq, list)
            materialized = list(seq)
            self.assertEqual(seq.total_routes, len(materialized))
            for idx, expected in enumerate(materialized):
                self.assertEqual(seq[idx], expected)
                self.assertEqual(seq.get_route_at_index(idx), expected)
            self.assertEqual(seq[-1], materialized[-1])
            self.assertEqual(list(reversed(seq)), list(reversed(materialized)))
            self.assertEqual(list(seq[1:-1]), materialized[1:-1])
            self.assertEqual(list(seq[::-2]), materialized[::-2])
            self.assertEqual(list(seq[:2] + seq[2:]), materialized)
            with self.assertRaises(IndexError):
                _ = seq[len(materialized)]
            with self.assertRaises(IndexError):
                _ = seq[-len(materialized) - 1]
            with self.assertRaises(TypeError):
                _ = seq[True]  # type: ignore[index]
            with self.assertRaises(TypeError):
                seq.get_route_at_index(True)  # type: ignore[arg-type]

        # 100 binary knobs in full mode -> 2^100 routes (> sys.maxsize), O(#knobs) memory.
        huge_db = BuildRouteKnobDatabase()
        self.assertTrue(
            huge_db.load_from_json(
                json.dumps(
                    {
                        "tuner_options": [
                            {
                                "option": f"-b{i}",
                                "allowed_values": "[on|off]",
                                "default_value": "on",
                            }
                            for i in range(100)
                        ]
                    }
                )
            )
        )
        huge_expr = " ".join(f"-b{i}=[on|off]" for i in range(100))
        _, huge_full = expand_build_routes(huge_expr, "full", huge_db)
        self.assertTrue(bool(huge_full))
        self.assertEqual(huge_full.total_routes, 1 << 100)
        self.assertEqual(huge_full[0], " ".join(f"-b{i}=on" for i in range(100)))
        self.assertEqual(huge_full[-1], " ".join(f"-b{i}=off" for i in range(100)))
        # Rightmost knob (-b99) is bit 0; knob -b49 is bit 50 (`1 << 50`), -b97 is bit 2 (`4`), -b99 is bit 0 (`1`).
        target_index = (1 << 50) + 5
        expected_parts = [
            f"-b{i}=off" if i in {49, 97, 99} else f"-b{i}=on" for i in range(100)
        ]
        self.assertEqual(huge_full[target_index], " ".join(expected_parts))
        sliced_huge = huge_full[1:4]
        self.assertEqual(sliced_huge.total_routes, 3)
        self.assertEqual(list(sliced_huge), [huge_full[1], huge_full[2], huge_full[3]])

        # 10 multi-valued knobs in mixed phase 2 -> 6^10 = 60,466,176 routes lazily.
        multi_db = BuildRouteKnobDatabase()
        self.assertTrue(
            multi_db.load_from_json(
                json.dumps(
                    {
                        "tuner_options": [
                            {
                                "option": f"-m{i}",
                                "allowed_values": "[0|1|2|3|4|5]",
                                "default_value": "0",
                            }
                            for i in range(10)
                        ]
                    }
                )
            )
        )
        multi_exprs, _ = expand_build_routes(
            " ".join(f"-m{i}=[0|1|2|3|4|5]" for i in range(10)), "mixed", multi_db
        )
        multi_phase2 = expand_routes_mixed(multi_exprs, multi_db, list(range(10)))
        self.assertEqual(multi_phase2.total_routes, 6**10)
        self.assertEqual(multi_phase2[0], " ".join(f"-m{i}=0" for i in range(10)))
        self.assertEqual(multi_phase2[-1], " ".join(f"-m{i}=5" for i in range(10)))


class TestAccuracyMetrics(unittest.TestCase):
    def test_perfect_match_zero_loss(self) -> None:
        t = torch.randn(8, 8)
        self.assertEqual(loss_l0(t, t), 0.0)
        self.assertEqual(loss_l1(t, t), 0.0)
        self.assertEqual(loss_l2(t, t), 0.0)
        self.assertEqual(loss_linf(t, t), 0.0)
        self.assertAlmostEqual(loss_cos(t, t), 0.0, places=5)

    def test_l0_fraction(self) -> None:
        ref = torch.zeros(4)
        actual = torch.tensor([0.0, 0.0, 1.0, 1.0])
        # atol=rtol=0 => half the elements differ
        self.assertAlmostEqual(loss_l0(actual, ref, atol=0.0, rtol=0.0), 0.5)

    def test_algorithm_dispatch(self) -> None:
        a = torch.ones(3)
        b = torch.zeros(3)
        self.assertGreater(compute_tensor_loss(a, b, "l1"), 0.0)
        self.assertGreater(compute_tensor_loss(a, b, "lInf"), 0.0)

    def test_nonfinite_loss_always_fails(self) -> None:
        self.assertTrue(accuracy_failed({"output": float("nan")}, 1.0))
        self.assertTrue(accuracy_failed({"output": float("inf")}, None))

    def test_all_metrics_reject_broadcastable_shape_mismatch(self) -> None:
        actual = torch.ones(2, 1)
        reference = torch.ones(2, 3)
        for metric in (loss_l0, loss_l1, loss_l2, loss_linf, loss_cos):
            with self.subTest(metric=metric.__name__):
                with self.assertRaisesRegex(ValueError, "Shape mismatch"):
                    metric(actual, reference)


class TestSettingsAndValidation(unittest.TestCase):
    def test_build_route_engine_invariant(self) -> None:
        a = CompilationSettings()
        b = CompilationSettings(build_route="-slice_fusion=off")
        ok, incompatible = settings_are_compatible(a, b)
        self.assertFalse(ok)
        self.assertIn("build_route", incompatible)

    def test_validate_mutually_exclusive_exprs(self) -> None:
        with self.assertRaises(ValueError):
            validate_tuning_options(
                CompilationSettings(
                    tune_build_routes="-a=[on|off]",
                    tune_build_route_file="/tmp/x.txt",
                )
            )

    def test_validate_unknown_tuning_search(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown tuning_search"):
            validate_tuning_options(
                CompilationSettings(
                    tune_build_routes="-a=[on|off]",
                    tuning_search="beam",
                )
            )

    def test_validate_unknown_accuracy_algorithm(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown accuracy_algorithm"):
            validate_tuning_options(
                CompilationSettings(
                    tune_build_routes="-a=[on|off]",
                    accuracy_algorithm="foo",
                )
            )

    def test_validate_continue_requires_cache(self) -> None:
        with self.assertRaises(ValueError):
            validate_tuning_options(CompilationSettings(tuning_continue=True))

    def test_dry_run_alone_is_requested_but_invalid(self) -> None:
        settings = CompilationSettings(tuning_dry_run=True)
        self.assertTrue(should_run_tuning(settings))
        with self.assertRaisesRegex(ValueError, "requires tune_build_routes"):
            validate_tuning_options(settings)

    def test_interpret_routes_dry_run_only_settings_to_validation(self) -> None:
        from torch_tensorrt._Input import Input
        from torch_tensorrt.dynamo.conversion._conversion import (
            interpret_module_to_result,
        )

        with mock.patch("torch_tensorrt.dynamo.tuning.require_global_perf_tuning"):
            with self.assertRaisesRegex(ValueError, "requires tune_build_routes"):
                interpret_module_to_result(
                    torch.fx.symbolic_trace(torch.nn.ReLU()),
                    [Input((1,))],
                    CompilationSettings(tuning_dry_run=True),
                )

    def test_accuracy_options_must_be_finite_and_nonnegative(self) -> None:
        invalid_settings = (
            CompilationSettings(accuracy_threshold=float("nan")),
            CompilationSettings(accuracy_threshold=-1.0),
            CompilationSettings(accuracy_atol=float("inf")),
            CompilationSettings(accuracy_rtol=-1.0),
        )
        for settings in invalid_settings:
            with self.subTest(settings=settings):
                with self.assertRaisesRegex(ValueError, "finite and non-negative"):
                    validate_tuning_options(settings)

    def test_child_exit_message(self) -> None:
        from torch_tensorrt.dynamo.tuning.sweeper import _child_exit_message

        self.assertIn("signal 6", _child_exit_message(-6))
        self.assertIn("code 1", _child_exit_message(1))

    def test_fx_meta_snapshot_drops_unpicklable_values(self) -> None:
        import io

        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch_tensorrt.dynamo.tuning.sweeper import _snapshot_fx_meta

        class Tiny(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.relu(x)

        gm = torch.fx.symbolic_trace(Tiny())
        mode = FakeTensorMode()
        with mode:
            fake = mode.from_tensor(torch.randn(2, 3))
        for node in gm.graph.nodes:
            if node.op != "call_function":
                continue
            node.meta["val"] = fake
            node.meta["original_aten"] = torch.ops.aten.relu.default
            node.meta["keep"] = 1
        snap = _snapshot_fx_meta(gm)
        buf = io.BytesIO()
        torch.save(snap, buf)
        relu_idx = [i for i, n in enumerate(gm.graph.nodes) if n.name == "relu"][0]
        relu_meta = snap["node_meta_list"][relu_idx]
        self.assertNotIn("original_aten", relu_meta)
        self.assertEqual(relu_meta["keep"], 1)
        self.assertIs(type(relu_meta["val"]), torch.Tensor)
        self.assertEqual(tuple(relu_meta["val"].shape), (2, 3))

    def test_partition_cache_path(self) -> None:
        from torch_tensorrt.dynamo.tuning.cache import (
            resolve_partition_tuning_cache_path,
            subgraph_partition_key,
        )

        g = torch.fx.symbolic_trace(torch.nn.ReLU())
        key = subgraph_partition_key(g)
        path = resolve_partition_tuning_cache_path("/tmp/tune.jsonl", g)
        self.assertEqual(path, f"/tmp/tune.{key}.jsonl")
        self.assertIsNone(resolve_partition_tuning_cache_path(None, g))

    def test_tune_expr_from_file(self) -> None:
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write("-slice_fusion=[on|off]\n")
            f.write("-copy_ppg=[on|off]\n")
            path = f.name
        expr = resolve_tuning_expression(tune_build_route_file=path)
        self.assertIn("-slice_fusion=[on|off]", expr)
        self.assertIn("-copy_ppg=[on|off]", expr)


class TestTuningCacheAndIPC(unittest.TestCase):
    def test_closed_child_error_pipe_preserves_trial_result(self) -> None:
        from torch_tensorrt._Input import Input
        from torch_tensorrt.dynamo.tuning import sweeper

        for operation in ("poll", "recv_bytes"):
            for error in (EOFError, BrokenPipeError):
                for exitcode in (0, -6):
                    with self.subTest(
                        operation=operation, error=error, exitcode=exitcode
                    ):
                        reader = mock.MagicMock()
                        reader.poll.return_value = True
                        getattr(reader, operation).side_effect = error("closed pipe")
                        writer = mock.MagicMock()
                        process = mock.Mock(exitcode=exitcode)
                        context = mock.Mock()

                        def make_process(*, target, args, daemon):
                            process.start.side_effect = lambda: torch.save(
                                _successful_trial(2.0), args[1]
                            )
                            return process

                        context.Process.side_effect = make_process
                        with (
                            mock.patch.object(
                                sweeper.multiprocessing,
                                "get_context",
                                return_value=context,
                            ),
                            mock.patch.object(
                                sweeper.multiprocessing,
                                "Pipe",
                                return_value=(reader, writer),
                            ),
                        ):
                            result = sweeper._spawn_route_trial(
                                module=torch.fx.symbolic_trace(torch.nn.ReLU()),
                                inputs=[Input((1,))],
                                sample_tensors=[torch.ones(1)],
                                trial_settings=CompilationSettings(),
                                route="-a=on",
                                iter_idx=0,
                                input_binding_names=None,
                                output_binding_names=None,
                            )
                        if exitcode:
                            self.assertTrue(result["crashed"])
                            self.assertIn("signal 6", result["error_message"])
                        else:
                            self.assertFalse(result["crashed"])
                            self.assertEqual(result["gpu_time"], 2.0)

    def test_child_error_pipe_preserves_errors(self) -> None:
        from torch_tensorrt._Input import Input
        from torch_tensorrt.dynamo.tuning import sweeper

        for failure in ("message", "poll", "recv_bytes"):
            with self.subTest(failure=failure):
                reader = mock.MagicMock()
                reader.poll.return_value = True
                reader.recv_bytes.return_value = (
                    b"Failed to write trial engine: disk full"
                )
                if failure != "message":
                    getattr(reader, failure).side_effect = OSError(
                        errno.EIO, "pipe I/O"
                    )
                context = mock.Mock()
                context.Process.return_value = mock.Mock(exitcode=0)
                error_type = RuntimeError if failure == "message" else OSError
                message = (
                    "Failed to write trial engine: disk full"
                    if failure == "message"
                    else "pipe I/O"
                )
                with (
                    mock.patch.object(
                        sweeper.multiprocessing, "get_context", return_value=context
                    ),
                    mock.patch.object(
                        sweeper.multiprocessing,
                        "Pipe",
                        return_value=(reader, mock.MagicMock()),
                    ),
                    self.assertRaisesRegex(error_type, message),
                ):
                    sweeper._spawn_route_trial(
                        module=torch.fx.symbolic_trace(torch.nn.ReLU()),
                        inputs=[Input((1,))],
                        sample_tensors=[torch.ones(1)],
                        trial_settings=CompilationSettings(),
                        route="-a=on",
                        iter_idx=0,
                        input_binding_names=None,
                        output_binding_names=None,
                    )

    def test_trtexec_style_cache_is_read(self) -> None:
        from torch_tensorrt.dynamo.tuning.cache import read_cache, read_iterations

        header = {
            "tuner_version": "test-1.0",
            "searching_algorithm": "fast",
            "tuning_expr": "-a=[on|off]",
        }
        row = {
            "iter": 0,
            "build_route": "-a=on",
            "crash": False,
            "error_message": "",
            "accuracy_loss": None,
            "gpu_time": 1.0,
        }
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write(json.dumps(header) + "\n")
            f.write(json.dumps(row) + "\n")
            path = f.name
        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
        parsed_header = read_cache(path)
        self.assertEqual(parsed_header.tuning_expr, "-a=[on|off]")
        self.assertEqual(parsed_header.completed_iterations, 1)
        self.assertEqual(read_iterations(path), [row])

    def test_resume_preserves_valid_unterminated_record_before_appending(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "tune.jsonl")
            cache.write_header(path, {"tuning_expr": "-a=[on|off]"})
            first = {"iter": 0, "build_route": "-a=on"}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(first))
            header, rows = cache.read_cache_for_resume(path)
            self.assertEqual(header.completed_iterations, 1)
            self.assertEqual(rows, [first])
            cache.append_iteration(
                path, iter_idx=1, build_route="-a=off", crashed=False
            )
            self.assertEqual(
                [row["iter"] for row in cache.read_iterations(path)], [0, 1]
            )

    def test_resume_does_not_discard_newline_terminated_corruption(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tune.jsonl"
            contents = b'{"tuning_expr":"-a=[on|off]"}\n{"iter":\n'
            path.write_bytes(contents)
            with self.assertRaises(json.JSONDecodeError):
                cache.read_cache_for_resume(str(path))
            self.assertEqual(path.read_bytes(), contents)

    def test_generated_sample_values_are_repeatable_without_rng_side_effect(
        self,
    ) -> None:
        from torch_tensorrt._Input import Input
        from torch_tensorrt.dynamo.tuning.sweeper import (
            _materialize_sample_tensors,
        )

        input_spec = Input((2, 3))
        rng_before = torch.random.get_rng_state()
        first = _materialize_sample_tensors([input_spec])
        rng_after = torch.random.get_rng_state()
        second = _materialize_sample_tensors([input_spec])
        self.assertTrue(torch.equal(rng_before, rng_after))
        self.assertTrue(torch.equal(first[0], second[0]))

    def test_child_nonzero_exit_overrides_result_file(self) -> None:
        from torch_tensorrt._Input import Input
        from torch_tensorrt.dynamo.tuning import sweeper

        class Process:
            exitcode = -6

            def __init__(self, args):
                self.args = args

            def start(self):
                torch.save({"crashed": False}, self.args[1])

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        class Context:
            def Process(self, *, target, args, daemon):
                return Process(args)

        module = torch.fx.symbolic_trace(torch.nn.ReLU())
        with mock.patch.object(
            sweeper.multiprocessing, "get_context", return_value=Context()
        ):
            result = sweeper._spawn_route_trial(
                module=module,
                inputs=[Input((1,))],
                sample_tensors=[torch.ones(1)],
                trial_settings=CompilationSettings(),
                route="-a=on",
                iter_idx=0,
                input_binding_names=None,
                output_binding_names=None,
            )
        self.assertTrue(result["crashed"])
        self.assertIn("signal 6", result["error_message"])

    def test_corrupt_child_result_becomes_crashed_trial(self) -> None:
        from torch_tensorrt._Input import Input
        from torch_tensorrt.dynamo.tuning import sweeper

        class Process:
            exitcode = 0

            def __init__(self, args):
                self.args = args

            def start(self):
                with open(self.args[1], "wb") as f:
                    f.write(b"not a torch result")

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        class Context:
            def Process(self, *, target, args, daemon):
                return Process(args)

        module = torch.fx.symbolic_trace(torch.nn.ReLU())
        created_dirs = []
        real_temporary_directory = tempfile.TemporaryDirectory

        def temporary_directory(*args, **kwargs):
            directory = real_temporary_directory(*args, **kwargs)
            created_dirs.append(directory.name)
            return directory

        with (
            mock.patch.object(
                sweeper.multiprocessing, "get_context", return_value=Context()
            ),
            mock.patch.object(
                sweeper.tempfile,
                "TemporaryDirectory",
                side_effect=temporary_directory,
            ),
        ):
            result = sweeper._spawn_route_trial(
                module=module,
                inputs=[Input((1,))],
                sample_tensors=[torch.ones(1)],
                trial_settings=CompilationSettings(),
                route="-a=on",
                iter_idx=0,
                input_binding_names=None,
                output_binding_names=None,
            )
        self.assertTrue(result["crashed"])
        self.assertIn("failed to load child result", result["error_message"])
        self.assertTrue(created_dirs)
        self.assertFalse(os.path.exists(created_dirs[0]))

    def test_missing_child_result_becomes_crashed_trial(self) -> None:
        from torch_tensorrt._Input import Input
        from torch_tensorrt.dynamo.tuning import sweeper

        process = mock.Mock(exitcode=0)
        process.is_alive.return_value = False
        context = mock.Mock()
        context.Process.return_value = process
        with mock.patch.object(
            sweeper.multiprocessing, "get_context", return_value=context
        ):
            result = sweeper._spawn_route_trial(
                module=torch.fx.symbolic_trace(torch.nn.ReLU()),
                inputs=[Input((1,))],
                sample_tensors=[torch.ones(1)],
                trial_settings=CompilationSettings(),
                route="-a=on",
                iter_idx=0,
                input_binding_names=None,
                output_binding_names=None,
            )
        self.assertTrue(result["crashed"])
        self.assertIn("without a result file", result["error_message"])

    def test_malformed_child_result_becomes_crashed_trial(self) -> None:
        from torch_tensorrt._Input import Input
        from torch_tensorrt.dynamo.tuning import sweeper

        malformed = sweeper._empty_trial_result(crashed=False, gpu_time=1.0)
        malformed["serialized_engine"] = b"engine"
        malformed["input_names"] = 1

        class Process:
            exitcode = 0

            def __init__(self, args):
                self.args = args

            def start(self):
                torch.save(malformed, self.args[1])

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        context = mock.Mock()
        context.Process.side_effect = lambda *, target, args, daemon: Process(args)
        with mock.patch.object(
            sweeper.multiprocessing, "get_context", return_value=context
        ):
            result = sweeper._spawn_route_trial(
                module=torch.fx.symbolic_trace(torch.nn.ReLU()),
                inputs=[Input((1,))],
                sample_tensors=[torch.ones(1)],
                trial_settings=CompilationSettings(),
                route="-a=on",
                iter_idx=0,
                input_binding_names=None,
                output_binding_names=None,
            )
        self.assertTrue(result["crashed"])
        self.assertIn("malformed child result", result["error_message"])

    def test_child_publishes_result_atomically(self) -> None:
        from torch_tensorrt.dynamo.tuning import sweeper

        with tempfile.TemporaryDirectory() as directory:
            payload_path = os.path.join(directory, "payload.pt")
            result_path = os.path.join(directory, "result.pt")
            torch.save({}, payload_path)
            expected = sweeper._empty_trial_result(crashed=False, gpu_time=1.0)
            error_conn = mock.Mock()
            with mock.patch.object(
                sweeper,
                "_execute_route_trial",
                new_callable=_TrialExecutorMock,
                return_value=expected,
            ):
                sweeper._tuning_trial_entry(payload_path, result_path, error_conn)
            error_conn.send_bytes.assert_not_called()
            self.assertEqual(
                torch.load(result_path, weights_only=False)["gpu_time"], 1.0
            )
            self.assertFalse(any(".partial." in name for name in os.listdir(directory)))

    def test_child_reports_result_write_failure_without_a_result_file(self) -> None:
        from torch_tensorrt.dynamo.tuning import sweeper

        with tempfile.TemporaryDirectory() as directory:
            payload_path = os.path.join(directory, "payload.pt")
            result_path = os.path.join(directory, "result.pt")
            torch.save({}, payload_path)
            error_conn = mock.Mock()
            with (
                mock.patch.object(
                    sweeper,
                    "_execute_route_trial",
                    new_callable=_TrialExecutorMock,
                    return_value=_successful_trial(2.0, None),
                ),
                mock.patch.object(
                    torch, "save", side_effect=OSError(errno.ENOSPC, "No space left")
                ),
            ):
                sweeper._tuning_trial_entry(payload_path, result_path, error_conn)
            self.assertFalse(os.path.exists(result_path))
            error_conn.send_bytes.assert_called_once()
            self.assertIn(
                b"Failed to publish trial result",
                error_conn.send_bytes.call_args.args[0],
            )

    def test_shared_payload_written_once_and_mmapped_across_trials(self) -> None:
        from torch_tensorrt._Input import Input
        from torch_tensorrt.dynamo.tuning import sweeper

        class Weighted(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.arange(12, dtype=torch.float32).reshape(3, 4)
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.matmul(x, self.weight)

        module = torch.fx.symbolic_trace(Weighted().eval())
        samples = [torch.ones(2, 3)]
        ref_outputs = torch.full((2, 4), 6.0)
        trial_payload_snapshots = []
        merged_weights = []
        mapped_tensor_refs = []
        load_torch_file = sweeper._load_torch_file

        def track_mapped_payload(path, *, mmap=False):
            payload = load_torch_file(path, mmap=mmap)
            if mmap:
                mapped_tensor_refs.extend(
                    weakref.ref(tensor)
                    for tensor in (
                        *payload["module"].parameters(),
                        *payload["sample_tensors"],
                        payload["reference_outputs"],
                    )
                )
            return payload

        class InProcessChild:
            exitcode = 0

            def __init__(self, target, args):
                self._target = target
                self._args = args

            def start(self):
                trial_payload_snapshots.append(
                    torch.load(self._args[0], map_location="cpu", weights_only=False)
                )
                _run_trial_in_process(self._target, self._args)

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        class Context:
            def Process(self, *, target, args, daemon):
                return InProcessChild(target, args)

        def fake_execute(payload):
            merged_weights.append(payload["module"].weight.detach().clone())
            idx = payload["iter_idx"]
            include_engine = (
                payload["best_time_so_far"] is None
                or (10.0 - idx) < payload["best_time_so_far"]
            )
            trial = _successful_trial(
                10.0 - idx,
                memoryview(f"engine_{idx}".encode("utf-8")) if include_engine else None,
            )
            trial["engine_omitted"] = not include_engine
            return trial

        with (
            mock.patch.object(
                sweeper.multiprocessing, "get_context", return_value=Context()
            ),
            mock.patch.object(
                sweeper,
                "_execute_route_trial",
                new_callable=_TrialExecutorMock,
                side_effect=fake_execute,
            ),
            mock.patch.object(
                sweeper, "_snapshot_fx_meta", wraps=sweeper._snapshot_fx_meta
            ) as snapshot_spy,
            mock.patch.object(sweeper, "_load_torch_file", new=track_mapped_payload),
        ):
            with sweeper._SweepIPCWorkspace() as workspace:
                sweep_root = workspace.root_dir
                for idx, best_so_far in enumerate((None, 10.0, 9.0)):
                    res = sweeper._spawn_route_trial(
                        module=module,
                        inputs=[Input((2, 3))],
                        sample_tensors=samples,
                        trial_settings=CompilationSettings(),
                        route=f"-a={idx}",
                        iter_idx=idx,
                        input_binding_names=["x"],
                        output_binding_names=["output"],
                        reference_outputs=ref_outputs,
                        best_time_so_far=best_so_far,
                        require_engine=False,
                        workspace=workspace,
                    )
                    self.assertFalse(res["crashed"], res.get("error_message"))
                    self.assertTrue(res.get("_staged_in_workspace"))
                    workspace.promote_staged_engine_to_best(route=f"-a={idx}")

                self.assertEqual(snapshot_spy.call_count, 1)
                self.assertEqual(
                    workspace.load_best_engine_bytes(route="-a=2"), b"engine_2"
                )
                self.assertTrue(os.path.isdir(sweep_root))
                self.assertEqual(len(mapped_tensor_refs), 9)
                self.assertTrue(all(ref() is None for ref in mapped_tensor_refs))

        self.assertFalse(os.path.exists(sweep_root))
        self.assertEqual(len(trial_payload_snapshots), 3)
        for snap in trial_payload_snapshots:
            self.assertIn("shared_payload_path", snap)
            self.assertNotIn("module", snap)
            self.assertNotIn("sample_tensors", snap)
            self.assertNotIn("reference_outputs", snap)
        for w in merged_weights:
            self.assertTrue(torch.equal(w, module.weight))

    def test_slower_trial_omits_engine_and_sweep_streams_winner_out_of_band(
        self,
    ) -> None:
        from torch_tensorrt._Input import Input
        from torch_tensorrt.dynamo.tuning import sweeper

        saved_result_dicts = []
        engine_files_written = []

        class InProcessChild:
            exitcode = 0

            def __init__(self, target, args):
                self._target = target
                self._args = args

            def start(self):
                _run_trial_in_process(self._target, self._args)
                saved_result_dicts.append(
                    torch.load(self._args[1], map_location="cpu", weights_only=False)
                )
                engine_files_written.append(os.path.isfile(f"{self._args[1]}.engine"))

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        class Context:
            def Process(self, *, target, args, daemon):
                return InProcessChild(target, args)

        # Route latencies: iter 0 -> 5.0ms (writes engine), iter 1 -> 8.0ms (slower, omits engine),
        # iter 2 -> 3.0ms (faster, writes engine and wins).
        latencies = {0: 5.0, 1: 8.0, 2: 3.0}

        def fake_execute(payload):
            idx = payload["iter_idx"]
            gpu_time = latencies[idx]
            best_so_far = payload.get("best_time_so_far")
            require_engine = payload.get("require_engine", True)
            include = require_engine or best_so_far is None or gpu_time < best_so_far
            out = _successful_trial(
                gpu_time,
                f"raw_plan_{idx}".encode("utf-8") if include else None,
            )
            out["engine_omitted"] = not include
            return out

        module = torch.fx.symbolic_trace(torch.nn.ReLU())
        with (
            mock.patch.object(sweeper, "require_global_perf_tuning"),
            mock.patch.object(
                sweeper, "get_all_build_routes_raw", return_value=_sample_knob_db_json()
            ),
            mock.patch.object(
                sweeper.multiprocessing, "get_context", return_value=Context()
            ),
            mock.patch.object(
                sweeper,
                "_execute_route_trial",
                new_callable=_TrialExecutorMock,
                side_effect=fake_execute,
            ),
        ):
            winner = sweeper.tune_subgraph(
                module,
                [Input((1,))],
                CompilationSettings(
                    tune_build_routes="-slice_fusion=[on|off] -copy_ppg=[on|off]",
                    tuning_search="fast",
                ),
            )

        # Result metadata files never inline raw engine bytes; slower iter 1 skips writing .engine.
        self.assertEqual(engine_files_written, [True, False, True])
        self.assertTrue(all(r["serialized_engine"] is None for r in saved_result_dicts))
        self.assertTrue(saved_result_dicts[1]["engine_omitted"])
        self.assertEqual(winner.serialized_engine, b"raw_plan_2")

    def test_unexpectedly_omitted_engine_when_faster_than_best_is_rejected(
        self,
    ) -> None:
        from torch_tensorrt._Input import Input
        from torch_tensorrt.dynamo.tuning import sweeper

        bad_omitted = _successful_trial(2.0, None)
        bad_omitted["engine_omitted"] = True

        class Process:
            exitcode = 0

            def __init__(self, args):
                self.args = args

            def start(self):
                torch.save(bad_omitted, self.args[1])

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        context = mock.Mock()
        context.Process.side_effect = lambda *, target, args, daemon: Process(args)
        with mock.patch.object(
            sweeper.multiprocessing, "get_context", return_value=context
        ):
            result = sweeper._spawn_route_trial(
                module=torch.fx.symbolic_trace(torch.nn.ReLU()),
                inputs=[Input((1,))],
                sample_tensors=[torch.ones(1)],
                trial_settings=CompilationSettings(),
                route="-a=on",
                iter_idx=1,
                input_binding_names=None,
                output_binding_names=None,
                best_time_so_far=5.0,
                require_engine=False,
            )
        self.assertTrue(result["crashed"])
        self.assertIn("no serialized engine", result["error_message"])

    def test_tuning_tmpdir_env_override(self) -> None:
        from torch_tensorrt.dynamo.tuning import sweeper

        with tempfile.TemporaryDirectory() as custom_root:
            nested = os.path.join(custom_root, "scratch")
            with mock.patch.dict(
                os.environ, {"TORCH_TRT_GLOBAL_PERF_TUNING_TMPDIR": nested}
            ):
                with sweeper._SweepIPCWorkspace() as workspace:
                    root = workspace.root_dir
                    self.assertTrue(root.startswith(nested + os.sep))
                    self.assertTrue(os.path.isdir(root))
                self.assertFalse(os.path.exists(root))


def _successful_trial(gpu_time: float, engine: bytes | memoryview | None = b"engine"):
    return {
        "crashed": False,
        "error_message": "",
        "accuracy_loss": None,
        "gpu_time": gpu_time,
        "serialized_engine": engine,
        "input_names": ["x"],
        "output_names": ["output"],
        "requires_output_allocator": False,
        "symbolic_shape_expressions": {},
        "requires_native_multidevice": False,
        "aliased_io": {},
        "pytorch_plugin_ops": [],
    }


class TestSweepReliability(unittest.TestCase):
    def setUp(self) -> None:
        from torch_tensorrt._Input import Input

        self.module = torch.fx.symbolic_trace(torch.nn.ReLU())
        self.inputs = [Input((1,))]
        self.knobs = _sample_knob_db_json()

    def _in_process_trial_context(self):
        """Run the real child entry point and file protocol without CUDA."""

        def make_process(*, target, args, daemon):
            process = mock.Mock(exitcode=0)
            process.is_alive.return_value = False
            process.start.side_effect = lambda: _run_trial_in_process(target, args)
            return process

        context = mock.Mock()
        context.Process.side_effect = make_process
        return context

    def _patch_sweep(self, trial_side_effect):
        from torch_tensorrt.dynamo.tuning import sweeper

        return (
            mock.patch.object(sweeper, "require_global_perf_tuning"),
            mock.patch.object(
                sweeper, "get_all_build_routes_raw", return_value=self.knobs
            ),
            mock.patch.object(
                sweeper,
                "_materialize_sample_tensors",
                return_value=[torch.tensor([0.25])],
            ),
            mock.patch.object(
                sweeper, "_spawn_route_trial", side_effect=trial_side_effect
            ),
        )

    def test_shared_payload_write_failure_leaves_routes_pending_for_resume(
        self,
    ) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        context = self._in_process_trial_context()
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {sweeper._TUNING_TMPDIR_ENV: directory}),
            mock.patch.object(sweeper, "require_global_perf_tuning"),
            mock.patch.object(
                sweeper, "get_all_build_routes_raw", return_value=self.knobs
            ),
            mock.patch.object(
                sweeper.multiprocessing, "get_context", return_value=context
            ),
        ):
            base = os.path.join(directory, "tune.jsonl")
            path = cache.resolve_partition_tuning_cache_path(base, self.module)
            assert path is not None
            with mock.patch.object(
                sweeper.torch,
                "save",
                side_effect=OSError(errno.ENOSPC, "No space left"),
            ) as save:
                with self.assertRaisesRegex(
                    RuntimeError, "Failed to write shared tuning payload"
                ):
                    sweeper.tune_subgraph(
                        self.module,
                        self.inputs,
                        CompilationSettings(
                            tune_build_routes="-slice_fusion=[on|off]",
                            tuning_cache_file=base,
                        ),
                    )
            save.assert_called_once()
            context.Process.assert_not_called()
            self.assertEqual(cache.read_iterations(path), [])
            self.assertEqual(os.listdir(directory), [os.path.basename(path)])

            with mock.patch.object(
                sweeper,
                "_execute_route_trial",
                new_callable=_TrialExecutorMock,
                side_effect=[_successful_trial(2.0), _successful_trial(1.0, b"winner")],
            ) as execute:
                result = sweeper.tune_subgraph(
                    self.module,
                    self.inputs,
                    CompilationSettings(tuning_continue=True, tuning_cache_file=base),
                )
            self.assertEqual(
                [call.args[0]["route"] for call in execute.call_args_list],
                ["-slice_fusion=on", "-slice_fusion=off"],
            )
            self.assertEqual(result.serialized_engine, b"winner")

    def test_shared_payload_mmap_failure_does_not_retry_without_mmap(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        context = self._in_process_trial_context()
        load = torch.load
        shared_load_modes = []

        def fail_shared_load(path, **kwargs):
            if os.path.basename(path) == "shared_payload.pt":
                shared_load_modes.append(kwargs.get("mmap"))
                raise RuntimeError("Cannot mmap shared payload")
            return load(path, **kwargs)

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {sweeper._TUNING_TMPDIR_ENV: directory}),
            mock.patch.object(sweeper, "require_global_perf_tuning"),
            mock.patch.object(
                sweeper, "get_all_build_routes_raw", return_value=self.knobs
            ),
            mock.patch.object(
                sweeper.multiprocessing, "get_context", return_value=context
            ),
            mock.patch.object(
                sweeper,
                "_execute_route_trial",
                new_callable=_TrialExecutorMock,
                side_effect=[_successful_trial(2.0), _successful_trial(1.0, b"winner")],
            ) as execute,
        ):
            base = os.path.join(directory, "tune.jsonl")
            path = cache.resolve_partition_tuning_cache_path(base, self.module)
            assert path is not None
            with mock.patch.object(torch, "load", side_effect=fail_shared_load):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Failed to load tuning payload.*Cannot mmap shared payload",
                ):
                    sweeper.tune_subgraph(
                        self.module,
                        self.inputs,
                        CompilationSettings(
                            tune_build_routes="-slice_fusion=[on|off]",
                            tuning_cache_file=base,
                        ),
                    )
            self.assertEqual(shared_load_modes, [True])
            execute.assert_not_called()
            context.Process.assert_called_once()
            self.assertEqual(cache.read_iterations(path), [])
            self.assertEqual(os.listdir(directory), [os.path.basename(path)])

            result = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(tuning_continue=True, tuning_cache_file=base),
            )
            self.assertEqual(
                [call.args[0]["route"] for call in execute.call_args_list],
                ["-slice_fusion=on", "-slice_fusion=off"],
            )
            self.assertEqual(result.serialized_engine, b"winner")

    def test_engine_write_failure_retries_faster_route_on_resume(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        context = self._in_process_trial_context()
        write_engine = sweeper._write_engine_file_atomic

        def fail_winner_write(engine, path):
            if engine == b"winner":
                raise OSError(errno.ENOSPC, "No space left")
            write_engine(engine, path)

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {sweeper._TUNING_TMPDIR_ENV: directory}),
            mock.patch.object(sweeper, "require_global_perf_tuning"),
            mock.patch.object(
                sweeper, "get_all_build_routes_raw", return_value=self.knobs
            ),
            mock.patch.object(
                sweeper.multiprocessing, "get_context", return_value=context
            ),
            mock.patch.object(
                sweeper,
                "_execute_route_trial",
                new_callable=_TrialExecutorMock,
                side_effect=[
                    _successful_trial(5.0),
                    _successful_trial(1.0, b"winner"),
                    _successful_trial(1.0, b"winner"),
                ],
            ) as execute,
        ):
            base = os.path.join(directory, "tune.jsonl")
            path = cache.resolve_partition_tuning_cache_path(base, self.module)
            assert path is not None
            with (
                mock.patch.object(
                    sweeper, "_write_engine_file_atomic", side_effect=fail_winner_write
                ),
                mock.patch.object(torch, "save", wraps=torch.save) as save,
                self.assertRaisesRegex(
                    RuntimeError, "Failed to write trial engine.*No space left"
                ),
            ):
                sweeper.tune_subgraph(
                    self.module,
                    self.inputs,
                    CompilationSettings(
                        tune_build_routes="-slice_fusion=[on|off]",
                        tuning_cache_file=base,
                    ),
                )
            # Only the first route publishes a result. Reporting ENOSPC does not
            # depend on writing metadata for the failed route.
            result_writes = [
                call
                for call in save.call_args_list
                if os.path.basename(call.args[1]).startswith("result.pt.partial.")
            ]
            self.assertEqual(len(result_writes), 1)
            prior_rows = cache.read_iterations(path)
            self.assertEqual(
                [(row["iter"], row["gpu_time"]) for row in prior_rows], [(0, 5.0)]
            )
            self.assertEqual(
                sorted(os.listdir(directory)),
                sorted(
                    [
                        os.path.basename(path),
                        f"{os.path.basename(path)}.best.0.engine",
                        f"{os.path.basename(path)}.best.0.pt",
                    ]
                ),
            )
            execute.reset_mock()

            result = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(tuning_continue=True, tuning_cache_file=base),
            )
            self.assertEqual(
                [call.args[0]["route"] for call in execute.call_args_list],
                ["-slice_fusion=off"],
            )
            self.assertEqual(result.serialized_engine, b"winner")
            self.assertEqual(
                sorted(os.listdir(directory)),
                sorted(
                    [
                        os.path.basename(path),
                        f"{os.path.basename(path)}.best.1.engine",
                        f"{os.path.basename(path)}.best.1.pt",
                    ]
                ),
            )
            rows = cache.read_iterations(path)
            self.assertEqual(rows[:1], prior_rows)
            self.assertEqual((rows[1]["iter"], rows[1]["gpu_time"]), (1, 1.0))

    def test_parent_trial_failures_leave_route_pending_for_resume(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        save, load = torch.save, torch.load
        stage = sweeper._SweepIPCWorkspace.stage_trial_engine
        replace = os.replace
        context = self._in_process_trial_context()
        create_process = context.Process.side_effect
        start_error = BlockingIOError(errno.EAGAIN, "Cannot start trial child")
        promotion_error = OSError(errno.EIO, "Cannot promote staged engine")

        def fail_payload_write(payload, path, **kwargs):
            if os.path.basename(path) == "payload.pt" and payload["iter_idx"] == 1:
                # PyTorch's zip writer can wrap a full disk as RuntimeError.
                raise RuntimeError("PytorchStreamWriter failed writing file")
            return save(payload, path, **kwargs)

        def fail_second_start(**kwargs):
            process = create_process(**kwargs)
            if failing_process.call_count == 2:
                process.start.side_effect = start_error
            return process

        failing_process = mock.Mock(side_effect=fail_second_start)

        def fail_result_read(path, **kwargs):
            if os.path.basename(path) == "result.pt" and execute.call_count == 2:
                raise OSError(errno.EIO, "Cannot read result")
            return load(path, **kwargs)

        def fail_engine_stage(workspace, path):
            if execute.call_count == 2:
                raise OSError(errno.EIO, "Cannot stage engine")
            return stage(workspace, path)

        def fail_engine_promotion(src, dst):
            if os.path.basename(dst) == "best.engine" and execute.call_count == 2:
                raise promotion_error
            return replace(src, dst)

        faults = (
            (torch, "save", fail_payload_write, "Failed to write trial payload"),
            (context, "Process", failing_process, "Failed to start child"),
            (torch, "load", fail_result_read, "Failed to read trial result"),
            (
                sweeper._SweepIPCWorkspace,
                "stage_trial_engine",
                fail_engine_stage,
                "Failed to stage trial engine",
            ),
            (
                os,
                "replace",
                fail_engine_promotion,
                r"Failed to promote staged engine .*staged_trial\.engine to .*best\.engine",
            ),
        )
        for owner, method, failure, message in faults:
            context.reset_mock()
            with (
                self.subTest(step=method),
                tempfile.TemporaryDirectory() as directory,
                mock.patch.dict(os.environ, {sweeper._TUNING_TMPDIR_ENV: directory}),
                mock.patch.object(sweeper, "require_global_perf_tuning"),
                mock.patch.object(
                    sweeper, "get_all_build_routes_raw", return_value=self.knobs
                ),
                mock.patch.object(
                    sweeper.multiprocessing, "get_context", return_value=context
                ),
                mock.patch.object(
                    sweeper,
                    "_execute_route_trial",
                    new_callable=_TrialExecutorMock,
                    side_effect=lambda payload: (
                        _successful_trial(5.0)
                        if payload["iter_idx"] == 0
                        else _successful_trial(1.0, b"winner")
                    ),
                ) as execute,
            ):
                base = os.path.join(directory, "tune.jsonl")
                path = cache.resolve_partition_tuning_cache_path(base, self.module)
                assert path is not None
                with (
                    mock.patch.object(owner, method, failure),
                    self.assertRaisesRegex(
                        RuntimeError, f"Build route '-slice_fusion=off': {message}"
                    ) as raised,
                ):
                    sweeper.tune_subgraph(
                        self.module,
                        self.inputs,
                        CompilationSettings(
                            tune_build_routes="-slice_fusion=[on|off]",
                            tuning_cache_file=base,
                        ),
                    )
                if owner is context:
                    self.assertIs(raised.exception.__cause__, start_error)
                    execute.assert_called_once()
                if owner is os:
                    self.assertIs(raised.exception.__cause__, promotion_error)
                prior_rows = cache.read_iterations(path)
                self.assertEqual(
                    [(row["iter"], row["gpu_time"]) for row in prior_rows], [(0, 5.0)]
                )
                self.assertEqual(
                    sorted(os.listdir(directory)),
                    sorted(
                        [
                            os.path.basename(path),
                            f"{os.path.basename(path)}.best.0.engine",
                            f"{os.path.basename(path)}.best.0.pt",
                        ]
                    ),
                )
                execute.reset_mock()

                result = sweeper.tune_subgraph(
                    self.module,
                    self.inputs,
                    CompilationSettings(tuning_continue=True, tuning_cache_file=base),
                )
                self.assertEqual(
                    [call.args[0]["route"] for call in execute.call_args_list],
                    ["-slice_fusion=off"],
                )
                self.assertEqual(result.serialized_engine, b"winner")
                rows = cache.read_iterations(path)
                self.assertEqual(rows[:-1], prior_rows)
                self.assertEqual((rows[-1]["iter"], rows[-1]["gpu_time"]), (1, 1.0))

    def test_winning_engine_read_failure_preserves_completed_trials(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        io_error = OSError(errno.EIO, "Cannot read winning engine")
        unreadable_engine = mock.mock_open()
        unreadable_engine.return_value.read.side_effect = io_error

        def fail_winner_read(path, *args, **kwargs):
            if os.path.basename(path) == "best.engine":
                return unreadable_engine(path, *args, **kwargs)
            return open(path, *args, **kwargs)

        def execute_trial(payload):
            if payload["iter_idx"] == 0:
                return _successful_trial(5.0)
            return _successful_trial(1.0, b"winner")

        context = self._in_process_trial_context()
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {sweeper._TUNING_TMPDIR_ENV: directory}),
            mock.patch.object(sweeper, "require_global_perf_tuning"),
            mock.patch.object(
                sweeper, "get_all_build_routes_raw", return_value=self.knobs
            ),
            mock.patch.object(
                sweeper.multiprocessing, "get_context", return_value=context
            ),
            mock.patch.object(
                sweeper,
                "_execute_route_trial",
                new_callable=_TrialExecutorMock,
                side_effect=execute_trial,
            ) as execute,
        ):
            base = os.path.join(directory, "tune.jsonl")
            path = cache.resolve_partition_tuning_cache_path(base, self.module)
            assert path is not None
            with (
                mock.patch.object(sweeper, "open", fail_winner_read, create=True),
                self.assertRaisesRegex(
                    RuntimeError, r"Build route '-slice_fusion=off': .*best\.engine"
                ) as raised,
            ):
                sweeper.tune_subgraph(
                    self.module,
                    self.inputs,
                    CompilationSettings(
                        tune_build_routes="-slice_fusion=[on|off]",
                        tuning_cache_file=base,
                    ),
                )
            self.assertIs(raised.exception.__cause__, io_error)
            self.assertIn(directory + os.sep, str(raised.exception))
            self.assertIn(sweeper._TUNING_TMPDIR_ENV, str(raised.exception))
            rows = cache.read_iterations(path)
            self.assertEqual(
                [(row["iter"], row["crash"], row["gpu_time"]) for row in rows],
                [(0, False, 5.0), (1, False, 1.0)],
            )
            self.assertEqual(
                sorted(os.listdir(directory)),
                sorted(
                    [
                        os.path.basename(path),
                        f"{os.path.basename(path)}.best.1.engine",
                        f"{os.path.basename(path)}.best.1.pt",
                    ]
                ),
            )
            execute.reset_mock()

            # Checkpointed winner sidecars allow resuming without rebuilding iter 1.
            result = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(tuning_continue=True, tuning_cache_file=base),
            )
            execute.assert_not_called()
            self.assertEqual(result.serialized_engine, b"winner")
            self.assertEqual(cache.read_iterations(path), rows)

            engine_path = Path(f"{path}.best.1.engine")
            for failure in ("missing", "truncated"):
                with self.subTest(failure=failure):
                    if failure == "missing":
                        engine_path.unlink()
                    else:
                        engine_path.write_bytes(b"w")
                    execute.reset_mock()
                    rebuilt = sweeper.tune_subgraph(
                        self.module,
                        self.inputs,
                        CompilationSettings(
                            tuning_continue=True, tuning_cache_file=base
                        ),
                    )
                    execute.assert_called_once()
                    self.assertEqual(
                        execute.call_args.args[0]["route"], "-slice_fusion=off"
                    )
                    self.assertEqual(rebuilt.serialized_engine, b"winner")
                    self.assertEqual(engine_path.read_bytes(), b"winner")
                    self.assertEqual(cache.read_iterations(path), rows)

    def test_interrupted_winner_append_resumes_from_committed_rows(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        append = cache.append_iteration
        for committed in (False, True):
            with (
                self.subTest(committed=committed),
                tempfile.TemporaryDirectory() as tmp,
            ):
                base = os.path.join(tmp, "tune.jsonl")
                path = cache.resolve_partition_tuning_cache_path(base, self.module)
                assert path is not None

                def interrupt_append(path, **kwargs):
                    if kwargs["iter_idx"] == 0:
                        append(path, **kwargs)
                        return
                    if committed:
                        append(path, **kwargs)
                    else:
                        with open(path, "ab") as f:
                            f.write(b'{"iter": 1, "error_message": "\xc3')
                    raise KeyboardInterrupt

                required, knobs, samples, spawn_trial = self._patch_sweep(
                    lambda **kw: _successful_trial(
                        2.0 - kw["iter_idx"], f"trial-{kw['iter_idx']}".encode()
                    )
                )
                with required, knobs, samples, spawn_trial as spawn:
                    with (
                        mock.patch.object(cache, "append_iteration", interrupt_append),
                        self.assertRaises(KeyboardInterrupt),
                    ):
                        sweeper.tune_subgraph(
                            self.module,
                            self.inputs,
                            CompilationSettings(
                                tune_build_routes="-slice_fusion=[on|off]",
                                tuning_search="fast",
                                tuning_cache_file=base,
                            ),
                        )
                    # Both generations survive until the JSONL commit state is known.
                    self.assertEqual(
                        Path(f"{path}.best.0.engine").read_bytes(), b"trial-0"
                    )
                    self.assertEqual(
                        Path(f"{path}.best.1.engine").read_bytes(), b"trial-1"
                    )
                    spawn.reset_mock()
                    spawn.side_effect = lambda **kw: _successful_trial(1.0, b"retried")
                    resumed = sweeper.tune_subgraph(
                        self.module,
                        self.inputs,
                        CompilationSettings(
                            tuning_continue=True, tuning_cache_file=base
                        ),
                    )
                self.assertEqual(
                    [call.kwargs["iter_idx"] for call in spawn.call_args_list],
                    [] if committed else [1],
                )
                self.assertEqual(
                    resumed.serialized_engine, b"trial-1" if committed else b"retried"
                )
                self.assertEqual(
                    [row["iter"] for row in cache.read_iterations(path)], [0, 1]
                )
                self.assertFalse(Path(f"{path}.best.0.engine").exists())

    def test_invalid_staged_engine_response_does_not_stop_sweep(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        forged = _successful_trial(0.1, None)
        forged["_staged_in_workspace"] = True
        missing = _successful_trial(0.2, None)
        missing["_engine_file"] = "result.pt.engine"
        context = self._in_process_trial_context()
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {sweeper._TUNING_TMPDIR_ENV: directory}),
            mock.patch.object(sweeper, "require_global_perf_tuning"),
            mock.patch.object(
                sweeper, "get_all_build_routes_raw", return_value=self.knobs
            ),
            mock.patch.object(
                sweeper.multiprocessing, "get_context", return_value=context
            ),
            mock.patch.object(
                sweeper,
                "_execute_route_trial",
                new_callable=_TrialExecutorMock,
                side_effect=[forged, missing, _successful_trial(1.0, b"winner")],
            ),
        ):
            base = os.path.join(directory, "tune.jsonl")
            result = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(
                    tune_build_routes="-kgen:codegen:cuda_tile=[1|2|3]",
                    tuning_cache_file=base,
                ),
            )
            path = cache.resolve_partition_tuning_cache_path(base, self.module)
            assert path is not None
            rows = cache.read_iterations(path)

        self.assertEqual(result.serialized_engine, b"winner")
        self.assertEqual([row["crash"] for row in rows], [True, True, False])
        self.assertIn("parent-only", rows[0]["error_message"])
        self.assertIn("missing engine file", rows[1]["error_message"])

    def _write_resume_cache(
        self,
        base_path,
        settings,
        expression,
        phase1_times,
        phase2_times=(),
    ):
        from torch_tensorrt.dynamo.tuning import cache
        from torch_tensorrt.dynamo.tuning.routes import (
            BuildRouteKnobDatabase,
            expand_build_routes,
            expand_routes_mixed,
            identify_positive_knobs,
        )

        db = BuildRouteKnobDatabase()
        self.assertTrue(db.load_from_json(self.knobs))
        path = cache.resolve_partition_tuning_cache_path(base_path, self.module)
        cache.write_header(
            path,
            {
                "tuner_version": db.tuner_version,
                "accuracy_algorithm": settings.accuracy_algorithm,
                "accuracy_parameter": {
                    "atol": settings.accuracy_atol,
                    "rtol": settings.accuracy_rtol,
                    "epsilon": settings.accuracy_threshold,
                },
                "searching_algorithm": "mixed",
                "tuning_expr": expression,
            },
        )
        exprs, phase1_routes = expand_build_routes(expression, "mixed", db)
        for index, gpu_time in enumerate(phase1_times):
            cache.append_iteration(
                path,
                iter_idx=index,
                build_route=phase1_routes[index],
                crashed=False,
                gpu_time_ms=gpu_time,
            )
        positive = identify_positive_knobs(exprs, phase1_times, db)
        phase2_routes = expand_routes_mixed(exprs, db, positive)
        for index, gpu_time in enumerate(phase2_times):
            cache.append_iteration(
                path,
                iter_idx=len(phase1_routes) + index,
                build_route=phase2_routes[index],
                crashed=False,
                gpu_time_ms=gpu_time,
            )
        return phase1_routes, phase2_routes

    def test_mixed_resume_finishes_phase1_then_phase2(self) -> None:
        from torch_tensorrt.dynamo.tuning.routes import (
            BuildRouteKnobDatabase,
            expand_routes_mixed,
        )
        from torch_tensorrt.dynamo.tuning.sweeper import tune_subgraph

        expression = "-slice_fusion=[on|off] -copy_ppg=[on|off]"
        db = BuildRouteKnobDatabase()
        self.assertTrue(db.load_from_json(self.knobs))
        exprs, _ = expand_build_routes(expression, "mixed", db)
        expected_phase2 = expand_routes_mixed(exprs, db, [0, 1])

        with tempfile.TemporaryDirectory() as directory:
            base = os.path.join(directory, "tune.jsonl")
            initial = CompilationSettings(
                tune_build_routes=expression,
                tuning_search="mixed",
                tuning_cache_file=base,
            )
            phase1, _ = self._write_resume_cache(base, initial, expression, [10.0])
            calls = []

            def trial(**kwargs):
                calls.append(kwargs)
                return _successful_trial(float(8 - len(calls)), bytes([len(calls)]))

            patches = self._patch_sweep(trial)
            with patches[0], patches[1], patches[2], patches[3]:
                result = tune_subgraph(
                    self.module,
                    self.inputs,
                    CompilationSettings(tuning_continue=True, tuning_cache_file=base),
                )
            called_routes = [call["route"] for call in calls]
            # Matching trtexec MixedSearch: remaining 2 phase-1 routes + all 4 phase-2 Cartesian routes.
            self.assertEqual(called_routes, phase1[1:] + expected_phase2)
            self.assertEqual(result.serialized_engine, bytes([len(calls)]))
            sample_ids = {id(call["sample_tensors"]) for call in calls}
            self.assertEqual(len(sample_ids), 1)

    def test_mixed_resume_continues_phase2_without_repeating(self) -> None:
        from torch_tensorrt.dynamo.tuning.sweeper import tune_subgraph

        expression = (
            "-slice_fusion=[on|off] -copy_ppg=[on|off] -kgen:codegen:cuda_tile=[0|1]"
        )
        with tempfile.TemporaryDirectory() as directory:
            base = os.path.join(directory, "tune.jsonl")
            initial = CompilationSettings(
                tune_build_routes=expression,
                tuning_search="mixed",
                tuning_cache_file=base,
            )
            phase1, phase2 = self._write_resume_cache(
                base, initial, expression, [10.0, 9.0, 8.0, 7.0], [6.0]
            )
            calls = []

            def trial(**kwargs):
                calls.append(kwargs)
                return _successful_trial(float(5 - len(calls)), bytes([len(calls)]))

            patches = self._patch_sweep(trial)
            with patches[0], patches[1], patches[2], patches[3]:
                tune_subgraph(
                    self.module,
                    self.inputs,
                    CompilationSettings(tuning_continue=True, tuning_cache_file=base),
                )
            self.assertEqual([call["route"] for call in calls], phase2[1:])
            self.assertEqual(len(phase1), 4)
            self.assertEqual(len(phase2), 8)

    def test_mixed_fast_resume_reconstructs_both_phases(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        expression = (
            "-slice_fusion=[on|off] -copy_ppg=[on|off] -kgen:codegen:cuda_tile=[0|1|2]"
        )
        # Right-to-left FastSearch phase 1 + MixedFastSearch phase 2:
        routes = [
            "-slice_fusion=on -copy_ppg=on -kgen:codegen:cuda_tile=1",
            "-slice_fusion=on -copy_ppg=on -kgen:codegen:cuda_tile=0",
            "-slice_fusion=on -copy_ppg=on -kgen:codegen:cuda_tile=2",
            "-slice_fusion=on -copy_ppg=off -kgen:codegen:cuda_tile=1",
            "-slice_fusion=off -copy_ppg=on -kgen:codegen:cuda_tile=1",
            "-slice_fusion=off -copy_ppg=off -kgen:codegen:cuda_tile=2",
            "-slice_fusion=on -copy_ppg=off -kgen:codegen:cuda_tile=2",
            "-slice_fusion=off -copy_ppg=on -kgen:codegen:cuda_tile=2",
            "-slice_fusion=off -copy_ppg=off -kgen:codegen:cuda_tile=1",
        ]
        # iter 1 (cuda_tile=0) is fast (0.1) but fails accuracy, so cuda_tile=2 (6.0),
        # copy_ppg=off (8.0), slice_fusion=off (9.0) are selected in that order.
        latencies = [10.0, 0.1, 6.0, 8.0, 9.0, 5.0, 4.0, 3.0, 2.0]

        def complete_trial(*, iter_idx, **kwargs):
            trial = _successful_trial(latencies[iter_idx], bytes([iter_idx]))
            if iter_idx == 1:
                # A fast but inaccurate value must not enter phase two.
                trial["error_message"] = "accuracy threshold exceeded"
            return trial

        for stop_at in (2, 6):
            with self.subTest(stop_at=stop_at), tempfile.TemporaryDirectory() as tmp:
                base = os.path.join(tmp, "tune.jsonl")
                path = cache.resolve_partition_tuning_cache_path(base, self.module)
                assert path is not None

                def interrupt_trial(*, iter_idx, stop_at=stop_at, **kwargs):
                    if iter_idx == stop_at:
                        raise RuntimeError("interrupted sweep")
                    return complete_trial(iter_idx=iter_idx, **kwargs)

                patches = self._patch_sweep(interrupt_trial)
                with patches[0], patches[1], patches[2], patches[3] as spawn:
                    with self.assertRaisesRegex(RuntimeError, "interrupted sweep"):
                        sweeper.tune_subgraph(
                            self.module,
                            self.inputs,
                            CompilationSettings(
                                tune_build_routes=expression,
                                tuning_cache_file=base,
                            ),
                        )
                    self.assertEqual(
                        cache.read_cache(path).searching_algorithm, "mixed-fast"
                    )
                    prior_rows = cache.read_iterations(path)
                    self.assertEqual(
                        [row["build_route"] for row in prior_rows], routes[:stop_at]
                    )
                    spawn.reset_mock()
                    spawn.side_effect = complete_trial
                    settings = CompilationSettings(
                        tuning_continue=True, tuning_cache_file=base
                    )
                    result = sweeper.tune_subgraph(self.module, self.inputs, settings)

                self.assertEqual(
                    [
                        (c.kwargs["iter_idx"], c.kwargs["route"])
                        for c in spawn.call_args_list
                    ],
                    list(enumerate(routes[stop_at:], start=stop_at)),
                )
                rows = cache.read_iterations(path)
                self.assertEqual(rows[:stop_at], prior_rows)
                self.assertEqual(
                    [(row["iter"], row["build_route"]) for row in rows],
                    list(enumerate(routes)),
                )
                self.assertEqual(settings.build_route, routes[-1])
                self.assertEqual(result.serialized_engine, bytes([len(routes) - 1]))

    def test_only_final_winner_is_inserted_into_engine_cache(self) -> None:
        from torch_tensorrt.dynamo.tuning import sweeper

        calls = []

        def trial(**kwargs):
            calls.append(kwargs)
            return _successful_trial(
                2.0 if len(calls) == 1 else 1.0, bytes([len(calls)])
            )

        engine_cache = mock.Mock()
        engine_cache.get_hash.return_value = "winner-hash"
        runtime = mock.Mock()
        engine = mock.Mock()
        runtime.deserialize_cuda_engine.return_value = engine
        patches = self._patch_sweep(trial)
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            mock.patch("tensorrt.Runtime", return_value=runtime),
            mock.patch(
                "torch_tensorrt.dynamo.conversion._conversion.insert_engine_to_cache"
            ) as insert,
        ):
            result = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(
                    tune_build_routes="-slice_fusion=[on|off]",
                    tuning_search="full",
                    cache_built_engines=True,
                    immutable_weights=False,
                ),
                engine_cache=engine_cache,
            )
        self.assertEqual(result.serialized_engine, b"\x02")
        insert.assert_called_once()
        runtime.deserialize_cuda_engine.assert_called_once_with(b"\x02")
        self.assertIs(insert.call_args.args[1].engine, engine)

    def test_engine_cache_round_trip_uses_weight_stripped_engine(self) -> None:
        from torch_tensorrt.dynamo._engine_cache import BaseEngineCache
        from torch_tensorrt.dynamo.conversion import _conversion

        class MemoryEngineCache(BaseEngineCache):
            def __init__(self):
                self.blobs = {}

            def save(self, hash, blob, *args, **kwargs):
                self.blobs[hash] = blob

            def load(self, hash, *args, **kwargs):
                return self.blobs.get(hash)

        serialization_config = mock.Mock()
        engine = mock.Mock()
        engine.create_serialization_config.return_value = serialization_config
        engine.serialize_with_config.return_value = b"stripped"
        engine_cache = MemoryEngineCache()
        result = _conversion.TRTInterpreterResult(
            engine=engine,
            input_names=["x"],
            output_names=["output"],
            requires_output_allocator=False,
            requires_native_multidevice=False,
            aliased_io={},
        )
        settings = CompilationSettings(
            build_route="-slice_fusion=off", immutable_weights=False
        )
        winner_hash = engine_cache.get_hash(self.module, self.inputs, settings)
        inserted = _conversion.insert_engine_to_cache(
            winner_hash, result, engine_cache, settings, self.inputs
        )
        self.assertTrue(inserted)
        serialization_config.set_flag.assert_called_once()
        cache_entry = engine_cache.check(winner_hash)
        self.assertIsNotNone(cache_entry)
        assert cache_entry is not None
        self.assertEqual(cache_entry[0], b"stripped")
        self.assertEqual(cache_entry[4].build_route, settings.build_route)

    def test_nonfinite_gpu_time_cannot_win(self) -> None:
        from torch_tensorrt.dynamo.tuning import sweeper

        for invalid_time in (float("nan"), float("inf"), 0.0, -1.0):
            with self.subTest(invalid_time=invalid_time):
                trials = iter(
                    [
                        _successful_trial(invalid_time, b"bad"),
                        _successful_trial(1.0, b"good"),
                    ]
                )
                patches = self._patch_sweep(lambda **kwargs: next(trials))
                with patches[0], patches[1], patches[2], patches[3]:
                    result = sweeper.tune_subgraph(
                        self.module,
                        self.inputs,
                        CompilationSettings(
                            tune_build_routes="-slice_fusion=[on|off]",
                            tuning_search="full",
                        ),
                    )
                self.assertEqual(result.serialized_engine, b"good")

    def test_reference_outputs_are_computed_once_and_reused(self) -> None:
        from torch_tensorrt.dynamo.tuning import sweeper

        calls = []
        reference_outputs = {"result": torch.tensor([1.25])}

        def trial(**kwargs):
            calls.append(kwargs)
            return _successful_trial(float(len(calls)))

        patches = self._patch_sweep(trial)
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            mock.patch.object(
                sweeper,
                "_compute_reference_outputs",
                return_value=reference_outputs,
            ) as compute_reference,
        ):
            sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(
                    tune_build_routes="-slice_fusion=[on|off]",
                    tuning_search="full",
                    accuracy_threshold=0.5,
                ),
            )

        compute_reference.assert_called_once()
        self.assertEqual(len(calls), 2)
        self.assertTrue(
            all(call["reference_outputs"] is reference_outputs for call in calls)
        )

    def test_dry_run_never_spawns_a_trial(self) -> None:
        from torch_tensorrt.dynamo.tuning import sweeper

        with (
            mock.patch.object(sweeper, "require_global_perf_tuning"),
            mock.patch.object(
                sweeper, "get_all_build_routes_raw", return_value=self.knobs
            ),
            mock.patch.object(sweeper, "_spawn_route_trial") as spawn,
        ):
            with self.assertRaisesRegex(RuntimeError, "no engines were built"):
                sweeper.tune_subgraph(
                    self.module,
                    self.inputs,
                    CompilationSettings(
                        tune_build_routes="-slice_fusion=[on|off]",
                        tuning_search="fast",
                        tuning_dry_run=True,
                    ),
                )
        spawn.assert_not_called()

    def test_timeout_allows_running_trial_to_finish_and_resumes_cleanly(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        # 5 routes in fast mode: baseline + 3 cuda_tile variants + 1 slice_fusion variant.
        # Budget = 4s, each trial costs 1.2s -> trials 0..3 start at 0.0, 1.2, 2.4, 3.6s,
        # trial 3 finishes at 4.8s (> 4s) without being killed, and trial 4 is not started.
        expression = "-slice_fusion=[on|off] -kgen:codegen:cuda_tile=[0|1|2|3]"
        clock = [0.0]
        created_processes = []

        def make_process(*, target, args, daemon):
            process = mock.Mock(exitcode=0)
            process.is_alive.return_value = False
            process.start.side_effect = lambda: _run_trial_in_process(target, args)
            created_processes.append(process)
            return process

        context = mock.Mock()
        context.Process.side_effect = make_process

        def execute_trial(payload):
            clock[0] += 1.2
            idx = payload["iter_idx"]
            return _successful_trial(10.0 - idx, f"engine_{idx}".encode("utf-8"))

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {sweeper._TUNING_TMPDIR_ENV: directory}),
            mock.patch.object(sweeper, "require_global_perf_tuning"),
            mock.patch.object(
                sweeper, "get_all_build_routes_raw", return_value=self.knobs
            ),
            mock.patch.object(
                sweeper.multiprocessing, "get_context", return_value=context
            ),
            mock.patch.object(
                sweeper,
                "_execute_route_trial",
                new_callable=_TrialExecutorMock,
                side_effect=execute_trial,
            ) as execute,
            mock.patch.object(sweeper.time, "monotonic", side_effect=lambda: clock[0]),
        ):
            base = os.path.join(directory, "tune.jsonl")
            path = cache.resolve_partition_tuning_cache_path(base, self.module)
            assert path is not None

            result = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(
                    tune_build_routes=expression,
                    tuning_search="fast",
                    tuning_timeout_s=4,
                    tuning_cache_file=base,
                ),
            )
            self.assertEqual(execute.call_count, 4)
            self.assertEqual(result.serialized_engine, b"engine_3")
            for proc in created_processes:
                proc.join.assert_called_once_with()
                proc.kill.assert_not_called()

            rows = cache.read_iterations(path)
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(not row["crash"] for row in rows))
            self.assertEqual([row["iter"] for row in rows], [0, 1, 2, 3])

            # Resume without a timeout: only the unstarted 5th trial (iter 4) runs.
            execute.reset_mock()
            resumed = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(tuning_continue=True, tuning_cache_file=base),
            )
            self.assertEqual(
                [call.args[0]["iter_idx"] for call in execute.call_args_list], [4]
            )
            self.assertEqual(resumed.serialized_engine, b"engine_4")
            all_rows = cache.read_iterations(path)
            self.assertEqual([row["iter"] for row in all_rows], [0, 1, 2, 3, 4])

    def test_phase2_timeout_allows_running_trial_to_finish(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        # 3 binary knobs -> 4 phase-1 trials + 4 mixed-fast phase-2 trials = 8 total.
        # Budget = 6s, 1.1s per trial -> 4 phase-1 trials finish at 4.4s,
        # phase-2 iter 0 starts at 4.4s -> 5.5s, phase-2 iter 1 starts at 5.5s -> 6.6s (> 6s),
        # and phase-2 iters 2..3 are skipped.
        expression = (
            "-slice_fusion=[on|off] -copy_ppg=[on|off] -kgen:codegen:cuda_tile=[0|1]"
        )
        clock = [0.0]
        calls = []

        def trial(**kwargs):
            clock[0] += 1.1
            idx = kwargs["iter_idx"]
            calls.append(idx)
            return _successful_trial(10.0 - idx, f"engine_{idx}".encode("utf-8"))

        patches = self._patch_sweep(trial)
        with (
            tempfile.TemporaryDirectory() as directory,
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            mock.patch.object(sweeper.time, "monotonic", side_effect=lambda: clock[0]),
        ):
            base = os.path.join(directory, "tune.jsonl")
            path = cache.resolve_partition_tuning_cache_path(base, self.module)
            assert path is not None

            result = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(
                    tune_build_routes=expression,
                    tuning_search="mixed-fast",
                    tuning_timeout_s=6,
                    tuning_cache_file=base,
                ),
            )
            self.assertEqual(calls, [0, 1, 2, 3, 4, 5])
            self.assertEqual(result.serialized_engine, b"engine_5")
            rows = cache.read_iterations(path)
            self.assertEqual([row["iter"] for row in rows], [0, 1, 2, 3, 4, 5])
            self.assertTrue(all(not row["crash"] for row in rows))

    def test_huge_full_search_space_streams_lazily_under_timeout_and_resume(
        self,
    ) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        # 80 binary knobs -> 2^80 routes (> sys.maxsize). Verify tune_subgraph streams
        # trials lazily by index without pre-allocating O(route_count) memory or failing len().
        huge_knobs = json.dumps(
            {
                "tuner_version": "test-1.0",
                "tuner_options": [
                    {
                        "option": f"-k{i}",
                        "allowed_values": f"-k{i}=[on|off]",
                        "default_value": "on",
                        "help": f"knob {i}",
                    }
                    for i in range(80)
                ],
            }
        )
        expression = " ".join(f"-k{i}=[on|off]" for i in range(80))
        clock = [0.0]
        seen_iters = []
        seen_routes = []

        def trial(**kwargs):
            clock[0] += 1.1
            idx = kwargs["iter_idx"]
            seen_iters.append(idx)
            seen_routes.append(kwargs["route"])
            return _successful_trial(10.0 - idx, f"engine_{idx}".encode("utf-8"))

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {sweeper._TUNING_TMPDIR_ENV: directory}),
            mock.patch.object(sweeper, "require_global_perf_tuning"),
            mock.patch.object(
                sweeper, "get_all_build_routes_raw", return_value=huge_knobs
            ),
            mock.patch.object(sweeper, "_spawn_route_trial", side_effect=trial),
            mock.patch.object(sweeper.time, "monotonic", side_effect=lambda: clock[0]),
        ):
            base = os.path.join(directory, "huge_tune.jsonl")
            path = cache.resolve_partition_tuning_cache_path(base, self.module)
            assert path is not None

            result = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(
                    tune_build_routes=expression,
                    tuning_search="full",
                    tuning_timeout_s=3,
                    tuning_cache_file=base,
                ),
            )
            self.assertEqual(seen_iters, [0, 1, 2])
            self.assertTrue(seen_routes[0].endswith("-k78=on -k79=on"))
            self.assertTrue(seen_routes[1].endswith("-k78=on -k79=off"))
            self.assertTrue(seen_routes[2].endswith("-k78=off -k79=on"))
            self.assertEqual(result.serialized_engine, b"engine_2")

            # Resume with another bounded timeout: skips cached 0..2 and runs 3..4.
            seen_iters.clear()
            clock[0] = 0.0
            resumed = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(
                    tuning_continue=True,
                    tuning_timeout_s=2,
                    tuning_cache_file=base,
                ),
            )
            self.assertEqual(seen_iters, [3, 4])
            self.assertEqual(resumed.serialized_engine, b"engine_4")
            rows = cache.read_iterations(path)
            self.assertEqual([row["iter"] for row in rows], [0, 1, 2, 3, 4])

    def test_resume_reuses_checkpointed_winner_engine_without_rebuilding(self) -> None:
        from torch_tensorrt.dynamo.tuning import cache, sweeper

        # Simulate non-deterministic TRT tactic selection: if iter 0 were ever rebuilt,
        # it would emit DIFFERENT bytes (``b"rebuilt_nondeterministic"``).
        iter0_builds = [0]
        clock = [0.0]

        def execute_trial(payload):
            clock[0] += 1.1
            idx = payload["iter_idx"]
            if idx == 0:
                iter0_builds[0] += 1
                engine_bytes = (
                    b"original_winner_plan"
                    if iter0_builds[0] == 1
                    else b"rebuilt_nondeterministic"
                )
                trial = _successful_trial(1.0, engine_bytes)
                trial["requires_output_allocator"] = True
                trial["aliased_io"] = {"output": ("x", "user")}
                trial["num_user_outputs"] = 1
                trial["pytorch_plugin_ops"] = ["custom::op"]
                return trial
            # All subsequent iterations are slower than iter 0 (1.0 ms).
            return _successful_trial(5.0 + idx, f"slow_{idx}".encode("utf-8"))

        context = self._in_process_trial_context()
        with (
            tempfile.TemporaryDirectory() as workspace_dir,
            tempfile.TemporaryDirectory() as cache_dir,
            mock.patch.dict(os.environ, {sweeper._TUNING_TMPDIR_ENV: workspace_dir}),
            mock.patch.object(sweeper, "require_global_perf_tuning"),
            mock.patch.object(
                sweeper, "get_all_build_routes_raw", return_value=self.knobs
            ),
            mock.patch.object(
                sweeper.multiprocessing, "get_context", return_value=context
            ),
            mock.patch.object(
                sweeper,
                "_execute_route_trial",
                new_callable=_TrialExecutorMock,
                side_effect=execute_trial,
            ) as execute,
            mock.patch.object(sweeper.time, "monotonic", side_effect=lambda: clock[0]),
            # Also exercise cross-filesystem EXDEV fallback in _link_or_copy_file_atomic.
            mock.patch.object(
                os, "link", side_effect=OSError(errno.EXDEV, "Cross-device link")
            ),
        ):
            base = os.path.join(cache_dir, "tune.jsonl")
            path = cache.resolve_partition_tuning_cache_path(base, self.module)
            assert path is not None

            # Run 1 stops after iter 0 and iter 1 (2 of 4 full routes).
            first = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(
                    tune_build_routes="-slice_fusion=[on|off] -copy_ppg=[on|off]",
                    tuning_search="full",
                    tuning_timeout_s=2,
                    tuning_cache_file=base,
                ),
            )
            self.assertEqual(
                [c.args[0]["iter_idx"] for c in execute.call_args_list], [0, 1]
            )
            self.assertEqual(first.serialized_engine, b"original_winner_plan")

            # Run 2 resumes: runs iter 2 and iter 3 (both slower), reuses iter 0's saved
            # engine directly without rebuilding iter 0.
            execute.reset_mock()
            clock[0] = 0.0
            resumed = sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(tuning_continue=True, tuning_cache_file=base),
            )
            self.assertEqual(
                [c.args[0]["iter_idx"] for c in execute.call_args_list], [2, 3]
            )
            self.assertEqual(iter0_builds[0], 1)
            self.assertEqual(resumed.serialized_engine, b"original_winner_plan")
            self.assertTrue(resumed.requires_output_allocator)
            self.assertEqual(resumed.aliased_io, {"output": ("x", "user")})
            self.assertEqual(resumed.num_user_outputs, 1)
            self.assertEqual(resumed.pytorch_plugin_ops, ["custom::op"])

            # Starting a fresh sweep prunes sidecars and partials, not user files.
            notes = Path(f"{path}.best.notes.txt")
            notes.write_text("keep", encoding="utf-8")
            partial = Path(f"{path}.best.0.engine.partial.123")
            partial.touch()
            clock[0] = 0.0
            sweeper.tune_subgraph(
                self.module,
                self.inputs,
                CompilationSettings(
                    tune_build_routes="-slice_fusion=[on|off]",
                    tuning_search="fast",
                    tuning_cache_file=base,
                ),
            )
            self.assertEqual(
                sorted(os.listdir(cache_dir)),
                sorted(
                    [
                        os.path.basename(path),
                        f"{os.path.basename(path)}.best.0.engine",
                        f"{os.path.basename(path)}.best.0.pt",
                        notes.name,
                    ]
                ),
            )
            self.assertEqual(notes.read_text(encoding="utf-8"), "keep")


class TestGPTAvailabilityAndIntegration(unittest.TestCase):
    def test_capability_probe(self) -> None:
        from torch_tensorrt.dynamo.tuning import is_global_perf_tuning_available

        # Should not raise; result depends on local TensorRT build.
        available = is_global_perf_tuning_available()
        self.assertIsInstance(available, bool)

    def test_small_tune_sweep(self) -> None:
        from torch_tensorrt.dynamo.tuning import (
            get_all_build_routes,
            is_global_perf_tuning_available,
        )

        if not torch.cuda.is_available() or not is_global_perf_tuning_available():
            self.skipTest("Global Performance Tuning or CUDA unavailable")

        import torch_tensorrt

        knobs = get_all_build_routes()
        options = knobs.get("tuner_options", [])
        binary = None
        for opt in options:
            allowed = opt.get("allowed_values", "")
            if "=[on|off]" in allowed:
                binary = opt["option"]
                break
        if binary is None:
            self.skipTest("No binary on/off knob found in tuner database")

        class Tiny(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.relu(x + 1.0)

        model = Tiny().eval().cuda()
        x = torch.randn(1, 8, device="cuda")
        expr = f"{binary}=[on|off]"
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
            cache_base = f.name

        compiled = torch_tensorrt.compile(
            model,
            ir="dynamo",
            arg_inputs=[x],
            min_block_size=1,
            tune_build_routes=expr,
            tuning_search="full",
            accuracy_threshold=0.5,
            accuracy_algorithm="cos",
            tuning_cache_file=cache_base,
        )
        with torch.no_grad():
            out = compiled(x)
            ref = model(x)
        self.assertTrue(torch.allclose(out, ref, rtol=1e-2, atol=1e-2))

        cache_dir = os.path.dirname(cache_base) or "."
        cache_stem = os.path.splitext(os.path.basename(cache_base))[0]
        partition_caches = [
            os.path.join(cache_dir, name)
            for name in os.listdir(cache_dir)
            if name != os.path.basename(cache_base)
            and name.startswith(cache_stem + ".")
            and name.endswith(".jsonl")
        ]
        self.assertTrue(partition_caches, "expected per-partition tuning cache file")
        with open(partition_caches[0], "r", encoding="utf-8") as f:
            lines = [ln for ln in f.readlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 3)  # header + 2 iters


if __name__ == "__main__":
    unittest.main()
