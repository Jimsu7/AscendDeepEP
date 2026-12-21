"""One-command-per-node ElasticBuffer accuracy + stage/bandwidth benchmark.

Based on Ascend/DeepEP @ 1926aa0. Run from the repository root, or place this
file next to benchmarks/clos/bench_v2_bandwidth.py. Single-node example:
python /path/to/bench_v2_bandwidth_jit.py --verify-jit --precision-only --expect-board 0x46 --expand 0

Each dtype/expand/AIV configuration gets a fresh torchrun group. No kernel or
public API instrumentation is installed. Precision is checked before profiling.
Both APIs use the default library scheduling policy; this entrypoint exposes
workload options, not manual scheduling knobs.
Defaults cover BF16/FP8 and expanded/non-expanded operations at 32 AIVs.
"""

from __future__ import annotations

import argparse
import datetime
from dataclasses import asdict
import itertools
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

# Only the benchmark helpers and CPU reference come from the checkout.
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] if (HERE / "stage_metrics.py").is_file() else Path.cwd()
if not (REPO / "benchmarks/clos/stage_metrics.py").is_file():
    raise SystemExit("Run this script from the Ascend/DeepEP checkout root.")
sys.path.insert(0, str(REPO / "benchmarks/clos"))

from stage_metrics import L2CacheFlush, L2_CACHE_FLUSH_BYTES, ProfileSamples, PROFILE_GUARD_ITERS
from stage_metrics import prepare_v2_sample

from route_workloads import (
    DEFAULTS as ROUTE_DEFAULTS,
    add_arguments as add_route_arguments,
    validate as validate_routes,
    statistics as route_statistics,
)

from stage_metrics import (
    LIMITS,
    V1_LIMITS,
    byte_ledger,
    file_identity,
    parse_profile,
    route_counts,
    summarize,
    write_csv,
    write_json,
)
from bandwidth_multinode import PeerGroup, collection_manifest, content_identity, library_identity, safe_path



def arguments(argv=None, *, description=None):
    p = argparse.ArgumentParser(
        description=description or __doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.set_defaults(api="v2", udma_auto_policy=True)
    p.add_argument(
        "--flush-l2-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="evict L2 with a reusable 256 MB buffer before every timed API call (default: enabled)",
    )
    p.add_argument(
        "--combine-bias",
        choices=("none", "two"),
        default="none",
        help="bias inputs for weighted combine only (default: none; two reproduces older benchmarks)",
    )
    p.add_argument("--ep-size", type=int, choices=(2, 4, 8, 16, 32, 64, 128, 256), default=8)
    p.add_argument(
        "--nnodes",
        type=int,
        choices=(1, 2, 4, 8, 16, 32),
        default=None,
        help="equal local rank count on each node; at most 16 devices per node",
    )
    p.add_argument("--node-rank", type=int, choices=range(32), default=0)
    p.add_argument("--master-addr", help="node 0 reachable IPv4 address/hostname; required for multi-node execution")
    p.add_argument("--master-port", type=int, default=29500, help="node coordination port; torchrun uses the next port")
    p.add_argument("--run-id", help="same unique suite name on all nodes; required for multi-node execution")
    p.add_argument("--rendezvous-timeout", type=int, default=300)
    p.add_argument("--collection-timeout", type=int, default=600)
    p.add_argument("--first-device", type=int, default=0)
    p.add_argument(
        "--aiv",
        type=int,
        choices=range(2, 65, 2),
        nargs="+",
        default=[32],
    )
    p.add_argument(
        "--notify-aiv",
        type=int,
        choices=[0, *range(8, 65, 2)],
        default=32,
        help="V2 fresh notify cores/channels; default 32, 0 inherits --aiv (UDMA peer only)",
    )
    p.add_argument("--dtypes", choices=("bf16", "fp8"), nargs="+", default=["bf16", "fp8"])
    p.add_argument("--expand", type=int, choices=(0, 1), nargs="+", default=[0, 1])
    for name, default in [
        ("num-tokens", 8192),
        ("hidden", 6144),
        ("num-topk", 8),
        ("experts-per-rank", 32),
        ("warmup", 10),
        ("iterations", 30),
        ("seed", 20260823),
        ("case-timeout", 1800),
    ]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument(
        "--huge-pages",
        action="store_true",
        help="request 1 GiB pages for the SHMEM workspace",
    )
    p.add_argument(
        "--output", type=Path, default=Path("bandwidth_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    )
    p.add_argument("--report-only", type=Path, help="recompute an existing run; never launches NPU work")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--verify-jit", action="store_true",
                   help="verify Direct UDMA JIT on one host: cold, reload, other cases, new empty cache")
    p.add_argument("--precision-only", action="store_true",
                   help="with --verify-jit: keep dispatch/combine accuracy checks and skip the profiler")
    p.add_argument("--expect-board", type=lambda s: int(s, 0),
                   help="with --verify-jit: check each physical device using DCMI, e.g. 0x46")
    add_route_arguments(p)
    args = p.parse_args(argv)
    if args.nnodes is None:
        args.nnodes = max(1, args.ep_size // 16)
    try:
        validate_routes(args)
    except ValueError as exc:
        p.error(str(exc))
    if any(
        getattr(args, n) <= 0
        for n in (
            "num_tokens",
            "hidden",
            "num_topk",
            "experts_per_rank",
            "iterations",
            "case_timeout",
            "rendezvous_timeout",
            "collection_timeout",
        )
    ):
        p.error("shape, iterations and timeout must be positive")
    if args.warmup < 0 or args.first_device < 0 or args.hidden % 128:
        p.error("warmup/first-device must be nonnegative; hidden must be a multiple of 128")
    if args.num_topk > min(128, args.ep_size * args.experts_per_rank):
        p.error("num-topk exceeds available experts or the supported bound")
    if any(len(v) != len(set(v)) for v in (args.aiv, args.dtypes, args.expand)):
        p.error("duplicate configurations are not allowed")
    if (args.precision_only or args.expect_board is not None) and not args.verify_jit:
        p.error("--precision-only and --expect-board require --verify-jit")
    if args.verify_jit and (args.nnodes != 1 or args.report_only):
        p.error("--verify-jit is a single-host launch. Use --report-only separately for saved profiles.")
    if not args.report_only:
        if args.ep_size % args.nnodes or not 1 <= local_world_size(args) <= 16 or args.node_rank >= args.nnodes:
            p.error("nnodes must divide ep-size with 1..16 local ranks; node-rank must be below nnodes")
        if not 1 <= args.master_port <= 65534:
            p.error("master-port must leave room for master-port + 1")
        if args.nnodes > 1:
            if (
                not args.master_addr
                or args.master_addr.strip().lower() in ("localhost", "0.0.0.0", "::1")
                or args.master_addr.startswith("127.")
            ):
                p.error("multi-node execution needs a reachable node 0 --master-addr, not loopback")
            if not args.run_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.run_id):
                p.error("multi-node execution needs the same --run-id (1..64 letters/digits/_/-) on all nodes")
    return args


def local_world_size(args):
    return args.ep_size // args.nnodes


def suite_contract(args):
    return {
        k: v for k, v in vars(args).items() if k not in ("node_rank", "first_device", "output", "report_only", "worker")
    }


def worker_command(args, case, path, *, entrypoint=None):
    command = [sys.executable, "-m", "torch.distributed.run", "--max-restarts=0"]
    if args.nnodes == 1:
        command.append("--standalone")
    else:
        command += [
            f"--nnodes={args.nnodes}",
            f"--node-rank={args.node_rank}",
            "--rdzv-backend=static",
            f"--rdzv-id={args.run_id}_{case['name']}",
            f"--master-addr={args.master_addr}",
            f"--master-port={args.master_port + 1}",
            f"--rdzv-conf=timeout={args.rendezvous_timeout}",
        ]
    command += [
        f"--nproc-per-node={local_world_size(args)}",
        str(Path(entrypoint or __file__).resolve()),
        "--worker",
        "--aiv",
        str(case["aiv"]),
        "--dtypes",
        case["dtype"],
        "--expand",
        str(case["expand"]),
        "--output",
        str(path),
    ]
    for key in (
        "ep_size",
        "nnodes",
        "node_rank",
        "first_device",
        "num_tokens",
        "hidden",
        "num_topk",
        "experts_per_rank",
        "warmup",
        "iterations",
        "seed",
        "case_timeout",
        "rendezvous_timeout",
        "collection_timeout",
        "master_port",
    ):
        value = getattr(args, key)
        if value is not None:
            command += ["--" + key.replace("_", "-"), str(value)]
    for key in ROUTE_DEFAULTS:
        value = getattr(args, key)
        if value is not None:
            command += ["--" + key.replace("_", "-"), str(value)]
    if hasattr(args, "notify_aiv"):
        command += ["--notify-aiv", str(args.notify_aiv)]
    if args.nnodes > 1:
        command += ["--master-addr", args.master_addr, "--run-id", args.run_id]
    if args.huge_pages:
        command.append("--huge-pages")
    command.append("--flush-l2-cache" if args.flush_l2_cache else "--no-flush-l2-cache")
    command += ["--combine-bias", args.combine_bias]
    if getattr(args, "verify_jit", False):
        command.append("--verify-jit")
        if args.precision_only:
            command.append("--precision-only")
    return command


def git_identity():
    def git(*args):
        r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    return dict(
        revision=git("rev-parse", "HEAD"),
        dirty=git("status", "--porcelain"),
        golden=file_identity(REPO / "tests/clos/common.py"),
        sources=[
            file_identity(p)
            for folder in ("deep_ep", "csrc", "kernels", "include", "benchmarks")
            for p in sorted((REPO / folder).rglob("*"))
            if p.is_file() and p.suffix in (".py", ".cpp", ".h")
        ],
    )


def loaded_identity():
    from deep_ep.backends import direct as clos
    import torch
    import torch_npu

    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split()
        if (
            len(parts) >= 6
            and ".so" in parts[-1]
            and any(
                tag in parts[-1]
                for tag in ("deep_ep", "deepep", "shmem", "libascendcl", "libruntime", "libhcomm", "libhccl")
            )
        ):
            path = Path(parts[-1])
            if not path.is_file():
                raise RuntimeError(f"loaded library disappeared: {path}")
            paths.add(path.resolve())
    if not any("kernel" in p.name for p in paths) or not any("shmem" in p.name for p in paths):
        raise RuntimeError("cannot identify loaded kernel/SHMEM libraries")
    return dict(
        pid=os.getpid(),
        python=sys.version,
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        python_module=file_identity(clos.__file__),
        libraries=[file_identity(p) for p in sorted(paths)],
    )


def check_idle(text, first_device, ep_size):
    """Require explicit health and empty process-table entries; unknown is not idle."""
    health = {
        int(m[0]): m[1] for m in re.findall(r"^\|\s*(\d+)\s*\|\s*Ascend[^|]*\|\s*(OK|Warning|Alarm)\s*\|", text, re.M)
    }
    idle = {int(n) for n in re.findall(r"No running processes found in NPU\s+(\d+)", text)}
    for device in range(first_device, first_device + ep_size):
        if device not in idle or health.get(device) not in ("OK", "Warning"):
            raise RuntimeError(f"NPU {device} is busy, unhealthy or cannot be verified; no job started")


def effective_udma_config(
    buffer, config=None, *, num_aiv=None, row_bytes=None, bf16=False, expanded=False, v2=True, combine_row_bytes=None
):
    """Report resolved runtime values rather than caller defaults (V1 uses Config)."""
    result = {
        name: getattr(buffer, name)
        for name in (
            "udma_schedule",
            "udma_dispatch_peer_order",
            "udma_combine_peer_order",
            "udma_ranks_per_group",
            "udma_peers_per_group_per_worker",
            "udma_workers_per_peer",
            "udma_qps_per_worker",
        )
    }
    policy = buffer.udma_auto_policy
    if policy is not None:
        if num_aiv is None:
            num_aiv = config.num_aiv if config is not None else 32
        if row_bytes is None:
            policy = policy.for_num_aiv(num_aiv)
            result["policy_scope"] = "buffer_default_only"
        else:
            plans = {
                op: policy.for_launch(
                    num_aiv,
                    row_bytes if op == "dispatch" else (combine_row_bytes or row_bytes),
                    op,
                    element_bytes=1 if op == "dispatch" and not bf16 else 2,
                    expanded=expanded and (op == "dispatch" or not v2),
                    v2=v2,
                )
                for op in ("dispatch", "combine", "weighted")
            }
            result["operation_plans"] = {op: asdict(plan) for op, plan in plans.items()}
            policy = plans["dispatch"]
            names = ("rank",)
            result.update(
                policy_scope="dispatch; see operation_plans for combine",
                udma_dispatch_peer_order=names[policy.peer_order],
                udma_combine_peer_order=names[plans["combine"].peer_order],
                udma_ranks_per_group=policy.ranks_per_group,
                udma_peers_per_group_per_worker=None,
                udma_workers_per_peer=policy.workers_per_peer,
                udma_qps_per_worker=policy.qps_per_worker,
            )
    for name in ("udma_peers_per_worker", "udma_wqes_per_visit"):
        result[name] = (
            getattr(policy, name.removeprefix("udma_"))
            if policy is not None
            else getattr(buffer if config is None else config, name)
        )
    result["udma_auto_policy"] = buffer.udma_auto_policy is not None
    return result


def parse_profile_collective(dist, error_path, *args, **kwargs):
    """Every live rank reports parsing success/failure before caller timing.

    This handles Python parsing errors, not a lost process/device. Preserve the
    original traceback locally and report all failing ranks to every participant.
    """
    profile, error = None, None
    try:
        profile = parse_profile(*args, **kwargs)
    except Exception:
        error = traceback.format_exc()
        try:
            write_json(error_path, dict(rank=dist.get_rank(), traceback=error))
        except Exception:
            error += "\nFailed to save parse error:\n" + traceback.format_exc()
    statuses = [None] * dist.get_world_size()
    dist.all_gather_object(statuses, dict(rank=dist.get_rank(), error=error))
    failures = [s for s in statuses if s["error"]]
    if failures:
        details = "\n".join(f"rank {s['rank']}: {s['error']}" for s in failures)
        raise RuntimeError("profiler parsing failed across ranks; caller timing cancelled:\n" + details)
    return profile


def worker(args):
    # Imports follow argument handling so --help/report-only need no NPU runtime.
    # Use the installed wheel; prepending the checkout can hide its native
    # extensions. Only the independent CPU reference comes from this tree.
    sys.path.insert(0, str(REPO / "tests/clos"))
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from deep_ep.backends.global_clos import ElasticBuffer
    from deep_ep import topk_idx_t
    import common as golden
    import profiling

    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != args.ep_size:
        raise RuntimeError("torchrun world size does not match EP size")
    local_rank = int(os.environ["LOCAL_RANK"])
    if (
        int(os.environ["LOCAL_WORLD_SIZE"]) != local_world_size(args)
        or not 0 <= local_rank < local_world_size(args)
        or rank != args.node_rank * local_world_size(args) + local_rank
    ):
        raise RuntimeError("torchrun local/global rank mapping does not match this node")
    args.num_aiv, args.dtype, expanded = args.aiv[0], args.dtypes[0], bool(args.expand[0])
    args.num_channels = args.notify_aiv or args.num_aiv
    args.expert_alignment = 1
    args.profile_warmup, args.profile_iters = args.warmup, args.iterations
    args.profile_sample_markers = True
    args.combine_notify = True
    args.all_rank_sync_each_iteration = True
    # The per-Buffer notify setting is shared by validation, warmup and capture.
    device = args.first_device + local_rank
    destination = args.output / f"rank{rank}"
    destination.mkdir(parents=True, exist_ok=False)
    started = time.time()
    write_json(
        destination / "process.json",
        dict(pid=os.getpid(), rank=rank, device=device, node_rank=args.node_rank, started=started),
    )
    try:
        torch.set_num_threads(1)
        routes = [golden._make_topk_idx(p, args) for p in range(args.ep_size)]
        counts = route_counts([r.tolist() for r in routes], args.experts_per_rank)
        write_json(
            destination / "route_load.json",
            route_statistics([r.tolist() for r in routes], args.experts_per_rank, args.route_group_size),
        )
        write_json(destination / "input_routes.json", routes[rank].tolist())
        torch.npu.set_device(device)
        dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=args.rendezvous_timeout))
        verify = getattr(args, "verify_jit", False)
        if verify:
            # Only launch on the physical devices that passed the host's idle/board checks.
            verify_devices(dist, args)
            torch.npu.synchronize()
            dist.barrier()
            started_buffer = time.perf_counter()
        buffer = ElasticBuffer(
            dist.group.WORLD,
            combine_notify=True,
            num_max_tokens_per_rank=args.num_tokens,
            hidden=args.hidden,
            num_topk=args.num_topk,
            use_fp8_dispatch=args.dtype == "fp8",
            explicitly_destroy=True,
            transport="udma",
            use_1g_huge_pages=args.huge_pages,
        )
        if verify:
            torch.npu.synchronize()
            buffer_ms = (time.perf_counter() - started_buffer) * 1000
            from deep_ep.backends.direct._native import load_native_module

            native = load_native_module()
            build = installed_jit()
            if native.dispatch_jit_enabled is not True or buffer.transport != "udma":
                raise RuntimeError("This worker did not use Direct UDMA with JIT enabled")
            if native.shmem_dynamic_meta != (build["mode"] == "dynamic"):
                raise RuntimeError("SHMEM mode in Direct extension differs from wheel metadata")
        # Local operators default to the supported device core count, not the
        # communication core count. Save it for live parsing and saved reports.
        from deep_ep.backends.direct.config import _MAX_NUM_AIV

        args.permute_aiv = args.unpermute_aiv = min(buffer.num_device_aiv, _MAX_NUM_AIV)
        args.effective_udma_config = effective_udma_config(
            buffer,
            num_aiv=args.num_aiv,
            row_bytes=args.hidden * (1 if args.dtype == "fp8" else 2),
            bf16=args.dtype == "bf16",
            expanded=expanded,
            combine_row_bytes=args.hidden * 2,
        )
        if rank == 0:
            print("EFFECTIVE_UDMA_CONFIG", json.dumps(args.effective_udma_config, sort_keys=True), flush=True)
        if getattr(args, "udma_auto_policy", False):
            args.resolved_udma_policy = args.effective_udma_config["operation_plans"]["dispatch"]
            if rank == 0:
                print("AUTO_POLICY", json.dumps(args.resolved_udma_policy, sort_keys=True), flush=True)
        identity = loaded_identity()
        identities = [None] * args.ep_size
        dist.all_gather_object(identities, library_identity(identity))
        if any(item != identities[0] for item in identities):
            raise RuntimeError("ranks loaded different library bytes or Python modules")
        idx = routes[rank].to("npu")
        x = golden._to_npu(golden._make_dispatch_x(rank, args))
        cached_x = golden._to_npu(golden._make_dispatch_x(rank, args, delta=1))
        weights = golden._make_weights(rank, args).to("npu")
        x_parts = x if isinstance(x, tuple) else (x,)
        input_bytes = sum(t.numel() * t.element_size() for t in (*x_parts, idx, weights))
        dispatch_ledger = byte_ledger(
            counts,
            rank,
            tokens=args.num_tokens,
            hidden=args.hidden,
            topk=args.num_topk,
            dtype=args.dtype,
            idx_bytes=idx.element_size(),
            op="dispatch",
        )
        if input_bytes != args.num_tokens * dispatch_ledger["official_logical_bytes_per_row"]:
            raise ValueError("logical row-byte formula does not match actual dispatch input tensors")

        def wait(result):
            profiling._consume_profile_result(result)
            return result

        def dispatch(value, handle=None):
            return buffer.dispatch(
                value,
                topk_idx=idx if handle is None else None,
                topk_weights=weights if handle is None else None,
                handle=handle,
                num_experts=args.ep_size * args.experts_per_rank,
                num_sms=args.num_aiv,
                notify_num_sms=args.notify_aiv,
                do_expand=expanded,
                expert_alignment=1,
                async_with_compute_stream=True,
            )

        def check_dispatch(result, delta=0, cached=False):
            recv, recv_idx, recv_weights, handle, _ = result
            ref = golden._dispatch_reference(rank, args, delta=delta)
            if expanded:
                exp = golden._permute_reference(
                    ref["recv_x"], ref["recv_topk_idx"], ref["recv_topk_weights"], ref["expert_counts"]
                )
                expected = exp["expanded_x"]
                expected_weights = exp["expanded_topk_weights"]
                if recv_idx is not None:
                    raise AssertionError("expanded output unexpectedly has rank topk indices")
                offsets, actual, mapping, aligned = handle._permute_layout
                for name, value, wanted in [
                    ("offsets", offsets, exp["expert_offsets"]),
                    ("expert counts", actual, exp["actual_expert_counts"]),
                    ("expand mapping", mapping, exp["recv_to_expanded_idx"]),
                ]:
                    golden._assert_equal(name, value, wanted)
                if aligned != ref["expert_counts"].tolist():
                    raise AssertionError("aligned expert counts mismatch")
            else:
                expected, expected_weights = ref["recv_x"], ref["recv_topk_weights"]
                if not cached:
                    golden._assert_equal("dispatch indices", recv_idx, ref["recv_topk_idx"])
                elif recv_idx is not None:
                    raise AssertionError("payload-only cached dispatch returned topk")
            if verify and args.dtype == "fp8":
                # Some PyTorch builds lack torch.equal for CPU FP8 tensors.
                if not isinstance(recv, tuple) or len(recv) != 2 or recv[0].dtype != expected[0].dtype:
                    raise AssertionError("FP8 payload type mismatch")
                golden._assert_equal("FP8 bits", recv[0].cpu().view(torch.uint8), expected[0].view(torch.uint8))
                golden._assert_equal("FP8 scales", recv[1], expected[1])
            else:
                golden._assert_equal("dispatch payload/scales", recv, expected)
            if not cached:
                golden._assert_equal("dispatch weights", recv_weights, expected_weights)
            elif recv_weights is not None:
                raise AssertionError("payload-only cached dispatch returned weights")
            for name, value, wanted in [
                ("src_idx", handle._dispatch_layout[3], ref["recv_src_idx"]),
                ("send_head", handle._dispatch_layout[5], ref["send_head"]),
                ("recv prefix", handle._dispatch_layout[2], ref["recv_channel_prefix"]),
            ]:
                golden._assert_equal(name, value, wanted)
            expected_rows = sum(counts["rows"][p][rank] for p in range(args.ep_size))
            if handle.num_recv_tokens != expected_rows:
                raise AssertionError("independent route count disagrees with actual receive rows")
            # Return independent CPU expert input, never use kernel output as golden.
            return golden._dequantize_x(expected, torch.bfloat16)

        if verify:
            torch.npu.synchronize()
            dist.barrier()
            started_dispatch = time.perf_counter()
        fresh = wait(dispatch(x))
        if verify:
            torch.npu.synchronize()
            first_ms = (time.perf_counter() - started_dispatch) * 1000
            write_json(destination / "jit_worker.json", dict(
                rank=rank, build=build, transport=buffer.transport, buffer_ms=buffer_ms,
                first_dispatch_ms=first_ms, pid=os.getpid(), device=device,
            ))
        if fresh[3].num_channels != (args.notify_aiv or args.num_aiv):
            raise AssertionError("notify channel count did not reach the handle")
        if fresh[3].num_sms != args.num_aiv:
            raise AssertionError("notify cores changed the communication core budget")
        expert_ref = check_dispatch(fresh)
        recv, _, recv_weights, handle, _ = fresh
        owned = golden._dequantize_x(recv, torch.bfloat16).clone()
        golden._assert_equal("expert input", owned, expert_ref)
        del expert_ref
        cached = wait(dispatch(cached_x, handle))
        check_dispatch(cached, delta=1, cached=True)
        del cached
        bias0 = bias1 = bias = None
        if args.combine_bias == "two":
            bias0 = torch.full((args.num_tokens, args.hidden), 0.5, dtype=torch.bfloat16)
            bias1 = (
                torch.arange(args.num_tokens * args.hidden, dtype=torch.float32)
                .remainder_(2048)
                .reshape(args.num_tokens, args.hidden)
                * 0.001
            ).to(torch.bfloat16)
            bias = (bias0.to("npu"), bias1.to("npu"))

        def combine(weighted):
            return buffer.combine(
                owned,
                handle,
                topk_weights=recv_weights if weighted else None,
                bias=bias if weighted else None,
                num_sms=args.num_aiv,
                async_with_compute_stream=True,
            )

        # Reproduce BF16 rounding at the expert unpermute boundary before rank reduction.
        source = golden._dequantize_x(golden._make_dispatch_x(rank, args), torch.bfloat16)
        for weighted in (False, True):
            result = wait(combine(weighted))
            expected = torch.zeros_like(source, dtype=torch.float32)
            if weighted and bias is not None:
                expected += bias0.float()
                expected += bias1.float()
            for peer in range(args.ep_size):
                mask = (routes[rank] >= peer * args.experts_per_rank) & (
                    routes[rank] < (peer + 1) * args.experts_per_rank
                )
                if expanded:
                    partial = torch.zeros_like(source, dtype=torch.float32)
                    for k in range(args.num_topk):
                        partial[mask[:, k]] += source[mask[:, k]].float()
                    expected += partial.to(torch.bfloat16).float()
                else:
                    rows = mask.any(1)
                    expected[rows] += source[rows].float()
            golden._assert_equal("combine payload", result[0], expected.to(torch.bfloat16))
            if weighted:
                expected_weights = golden._make_weights(rank, args).clone()
                expected_weights[routes[rank] == -1] = 0
                golden._assert_equal("combine weights", result[1], expected_weights)
            elif result[1] is not None:
                raise AssertionError("unweighted combine returned weights")
            del result, expected
        del source, bias0, bias1
        torch.npu.synchronize()
        write_json(
            destination / "precision.json",
            dict(
                passed=True,
                fresh=True,
                cached=True,
                combine_unweighted=True,
                combine_weighted=True,
                combine_bias=args.combine_bias,
                combine_weighted_two_bias=args.combine_bias == "two",
            ),
        )
        print(f"PRECISION_PASSED rank={rank}", flush=True)
        if verify and args.precision_only:
            dist.barrier()
            buffer.destroy()
            torch.npu.synchronize()
            dist.destroy_process_group()
            write_json(destination / "exit.json", dict(code=0, ended=time.time()))
            return
        operators = {}
        flush_cache = L2CacheFlush(torch, buffer, args.flush_l2_cache)
        functions = dict(
            dispatch=lambda: dispatch(x),
            **{"cached-dispatch": lambda: dispatch(cached_x, handle)},
            combine_unweighted=lambda: combine(False),
            combine_weighted=lambda: combine(True),
        )

        def before_iteration():
            # Evict first, then align every rank immediately before the sample.
            # Both eviction and the blocking rendezvous stay outside all timers.
            prepare_v2_sample(buffer, flush_cache)

        for op, fn in functions.items():
            dist.barrier()
            print(
                f"PROFILE_BEGIN rank={rank} op={op} host_sync_each_iteration=True all_rank_sync_each_iteration=True",
                flush=True,
            )
            args.profile_dir = str(destination / op / "profiler")
            try:
                profiling._profile_operator(
                    rank,
                    args,
                    op,
                    fn,
                    sample_callback=ProfileSamples(torch),
                    guard_iters=PROFILE_GUARD_ITERS,
                    synchronize_each_iteration=True,
                    before_iteration=before_iteration,
                )
            except profiling._ProfileComplete:
                pass
            profile = parse_profile_collective(
                dist,
                destination / op / "profile_error.json",
                args.profile_dir,
                op,
                expanded,
                args.iterations,
                device,
                args.num_aiv,
                flush_l2_cache=args.flush_l2_cache,
                sample_markers=True,
                all_rank_sync_each_iteration=True,
                notify_aiv=args.notify_aiv,
                permute_aiv=args.permute_aiv,
                unpermute_aiv=args.unpermute_aiv,
            )
            # Independent caller-stream samples; do not subtract from profiler kernel times.
            profile["sampling"]["host_sync_each_iteration"] = True
            profile["sampling"]["combine_notify"] = True
            profile["sampling"]["combine_notify_profile_only"] = False
            dist.barrier()
            for _ in range(args.warmup):
                before_iteration()
                wait(fn())
                torch.npu.synchronize()
            torch.npu.synchronize()
            caller = []
            for _ in range(args.iterations):
                start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                before_iteration()
                start.record()
                result = wait(fn())
                end.record()
                end.synchronize()
                elapsed = float(start.elapsed_time(end)) * 1000
                if not 0 < elapsed < float("inf"):
                    raise ValueError("invalid caller stream duration")
                caller.append(elapsed)
                del result
            operators[op] = dict(
                profile=profile,
                caller_us=caller,
                bytes=byte_ledger(
                    counts,
                    rank,
                    tokens=args.num_tokens,
                    hidden=args.hidden,
                    topk=args.num_topk,
                    dtype=args.dtype,
                    idx_bytes=torch.empty((), dtype=topk_idx_t).element_size(),
                    op=op,
                ),
            )
            write_json(destination / op / "measurement.json", operators[op])
        dist.barrier()
        if library_identity(loaded_identity()) != library_identity(identity):
            raise RuntimeError("loaded libraries changed during benchmark")
        buffer.destroy()
        torch.npu.synchronize()
        write_json(
            destination / "result.json",
            dict(
                rank=rank,
                device=device,
                precision_passed=True,
                destroyed=True,
                route_counts=counts,
                identity=identity,
                operators=operators,
                input_routes=file_identity(destination / "input_routes.json"),
                config={
                    k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if not k.startswith("_")
                },
            ),
        )
        dist.destroy_process_group()
        write_json(destination / "exit.json", dict(code=0, ended=time.time()))
        print(f"CASE_PASSED rank={rank}", flush=True)
    except BaseException:
        write_json(destination / "exit.json", dict(code=1, ended=time.time(), traceback=traceback.format_exc()))
        raise


def rank_directory(case_path, rank, plan):
    node = rank // (plan["arguments"]["ep_size"] // plan["arguments"].get("nnodes", 1))
    if node:
        return case_path / f"peer_node{node}" / f"rank{rank}"
    return case_path / f"rank{rank}"


def verify_collection(root):
    manifest = json.loads((root / "collection.json").read_text(encoding="utf-8"))
    if not manifest["passed"] or not manifest["files"]:
        raise ValueError("peer collection incomplete")
    seen = set()
    for item in manifest["files"]:
        if item["relative"] in seen:
            raise ValueError("duplicate peer artifact")
        seen.add(item["relative"])
        actual = file_identity(safe_path(root, item["relative"]))
        if any(actual[k] != item[k] for k in ("size", "sha256")):
            raise ValueError(f"peer artifact changed: {item['relative']}")


def report(root):
    root = Path(root).resolve()
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    if plan["format_version"] != 2:
        raise ValueError("unsupported benchmark report format")
    if plan["arguments"].get("precision_only"):
        raise ValueError("No profile in a precision-only run. Read jit_check.json instead.")
    api = plan["api"]
    if api not in ("v1", "v2"):
        raise ValueError("unknown benchmark API")
    limits = V1_LIMITS if api == "v1" else LIMITS
    nnodes = plan["arguments"].get("nnodes", 1)
    dual = nnodes > 1
    if dual and plan["arguments"]["node_rank"] != 0:
        raise ValueError("the complete report is in the node0 output directory")
    rows, raw_samples, kernels, artifacts, completed = [], [], [], [], []
    workloads, policies, effective_configs = {}, {}, {}
    expected_route_hash = None
    for case in plan["cases"]:
        path = root / case["name"]
        for node in range(1, nnodes):
            verify_collection(path / f"peer_node{node}")
        independent_counts = route_counts(
            [
                json.loads((rank_directory(path, rank, plan) / "input_routes.json").read_text(encoding="utf-8"))
                for rank in range(plan["arguments"]["ep_size"])
            ],
            plan["arguments"]["experts_per_rank"],
        )
        raw_routes = [
            json.loads((rank_directory(path, rank, plan) / "input_routes.json").read_text(encoding="utf-8"))
            for rank in range(plan["arguments"]["ep_size"])
        ]
        workload = route_statistics(
            raw_routes, plan["arguments"]["experts_per_rank"], plan["arguments"].get("route_group_size")
        )
        workloads[case["name"]] = workload
        if "route_mode" in plan["arguments"]:
            if expected_route_hash is not None and workload["route_sha256"] != expected_route_hash:
                raise ValueError("routing changed between dtype/expand/AIV cases")
            expected_route_hash = workload["route_sha256"]
        records = []
        for rank in range(plan["arguments"]["ep_size"]):
            rank_dir = rank_directory(path, rank, plan)
            record = json.loads((rank_dir / "result.json").read_text(encoding="utf-8"))
            ex = json.loads((rank_dir / "exit.json").read_text(encoding="utf-8"))
            if ex["code"] != 0 or not record["precision_passed"] or not record["destroyed"] or record["rank"] != rank:
                raise ValueError(f"{rank_dir}: failed rank")
            config = record["config"]
            effective = config.get("effective_udma_config")
            if effective is not None:
                if case["name"] in effective_configs and effective_configs[case["name"]] != effective:
                    raise ValueError("ranks resolved different effective UDMA configurations")
                effective_configs[case["name"]] = effective
            for key in ROUTE_DEFAULTS:
                if config.get(key) != plan["arguments"].get(key):
                    raise ValueError(f"route configuration mismatch: {key}")
            if config["api"] != api:
                raise ValueError("mixed V1/V2 rank results")
            if (config["num_aiv"], config["dtype"], config["expand"][0]) != (
                case["aiv"],
                case["dtype"],
                case["expand"],
            ):
                raise ValueError("case configuration mismatch")
            for key, default in (
                ("peers_per_worker", None),
                ("wqes_per_visit", None),
                ("dispatch_peer_order", "rank"),
                ("combine_peer_order", "rank"),
                ("ranks_per_group", None),
                ("peers_per_group_per_worker", None),
                ("workers_per_peer", 1),
                ("qps_per_worker", 1),
                ("udma_schedule", "peer"),
                ("sweep_plan_sha256", None),
                ("udma_auto_policy", False),
                ("flush_l2_cache", False),
                ("combine_bias", "two"),
                ("profile_sample_markers", False),
                ("combine_notify", False),
                ("all_rank_sync_each_iteration", False),
            ):
                if config.get(key, default) != plan["arguments"].get(key, default):
                    raise ValueError(f"peer order configuration mismatch: {key}")
            if plan["arguments"].get("udma_auto_policy", False):
                resolved = config.get("resolved_udma_policy")
                if not resolved or resolved.get("world_size") != plan["arguments"]["ep_size"]:
                    raise ValueError("missing or invalid resolved automatic policy")
                if case["name"] in policies and policies[case["name"]] != resolved:
                    raise ValueError("ranks resolved different automatic policies")
                policies[case["name"]] = resolved
            for key in (
                "ep_size",
                "num_tokens",
                "hidden",
                "num_topk",
                "experts_per_rank",
                "iterations",
                "warmup",
                "seed",
                "huge_pages",
            ):
                if config[key] != plan["arguments"][key]:
                    raise ValueError(f"rank configuration mismatch: {key}")
            if dual:
                local_size = plan["arguments"]["ep_size"] // nnodes
                node = rank // local_size
                peer_plan = root / ("peer_plan.json" if node == 1 else f"peer_plan_node{node}.json")
                node_args = (plan if node == 0 else json.loads(peer_plan.read_text(encoding="utf-8")))["arguments"]
                if (
                    config["node_rank"] != node
                    or config["run_id"] != plan["arguments"]["run_id"]
                    or record["device"] != node_args["first_device"] + rank % local_size
                ):
                    raise ValueError("node/rank/device identity mismatch")
            actual_routes = file_identity(rank_dir / "input_routes.json")
            if any(actual_routes[k] != record["input_routes"][k] for k in ("size", "sha256")):
                raise ValueError("input routes changed")
            if record["route_counts"] != independent_counts:
                raise ValueError("byte counts disagree with independently reconstructed input routing")
            if set(record["operators"]) != {"dispatch", "cached-dispatch", "combine_unweighted", "combine_weighted"}:
                raise ValueError("missing operator measurement")
            for data in record["operators"].values():
                if len(data["caller_us"]) != config["iterations"] or not all(
                    0 < v < float("inf") for v in data["caller_us"]
                ):
                    raise ValueError("invalid caller-stream samples")
            if records and record["route_counts"] != records[0]["route_counts"]:
                raise ValueError("rank route ledgers disagree")
            if records and library_identity(record["identity"]) != library_identity(records[0]["identity"]):
                raise ValueError("ranks loaded different libraries")
            for op, data in record["operators"].items():
                for artifact in data["profile"]["artifacts"]:
                    # Resolve under the current report root, so copied bundles can be re-reviewed.
                    original = Path(artifact["path"]).resolve()
                    suffix = original.relative_to((Path(config["output"]) / f"rank{rank}").resolve())
                    local = safe_path(rank_dir, suffix.as_posix())
                    actual = file_identity(local)
                    if (actual["size"], actual["sha256"]) != (artifact["size"], artifact["sha256"]):
                        raise ValueError(f"raw artifact changed: {local}")
                    artifacts.append(dict(case=case["name"], rank=rank, op=op, **actual))
                data["profile"] = parse_profile(
                    rank_dir / op / "profiler",
                    op,
                    bool(case["expand"]),
                    config["iterations"],
                    record["device"],
                    case["aiv"],
                    api=api,
                    flush_l2_cache=config["flush_l2_cache"],
                    sample_markers=config["profile_sample_markers"],
                    notify_aiv=config["notify_aiv"] if api == "v2" else case["aiv"],
                    permute_aiv=config["permute_aiv"] if api == "v2" else case["aiv"],
                    unpermute_aiv=config["unpermute_aiv"] if api == "v2" else case["aiv"],
                    all_rank_sync_each_iteration=config["all_rank_sync_each_iteration"] if api == "v2" else False,
                )
                import_size = plan["topk_idx_bytes"]
                expected = byte_ledger(
                    record["route_counts"],
                    rank,
                    tokens=config["num_tokens"],
                    hidden=config["hidden"],
                    topk=config["num_topk"],
                    dtype=case["dtype"],
                    idx_bytes=import_size,
                    op=op,
                )
                if data["bytes"] != expected:
                    raise ValueError("byte ledger changed")
                raw_samples.extend(dict(case=case["name"], rank=rank, op=op, **s) for s in data["profile"]["samples"])
                kernels.extend(dict(case=case["name"], rank=rank, op=op, **s) for s in data["profile"]["kernels"])
            records.append(record)
        for launcher in [path] + [path / f"peer_node{node}" for node in range(1, nnodes)]:
            status = json.loads((launcher / "launcher_exit.json").read_text(encoding="utf-8"))
            if status["code"] != 0 or status.get("suite_aborted"):
                raise ValueError("nonzero launcher exit")
        rows.extend(
            dict(
                case=case["name"],
                aiv=case["aiv"],
                dtype=case["dtype"],
                expanded=case["expand"],
                flush_l2_cache=plan["arguments"].get("flush_l2_cache", False),
                l2_flush_bytes=L2_CACHE_FLUSH_BYTES if plan["arguments"].get("flush_l2_cache", False) else 0,
                combine_bias=plan["arguments"].get("combine_bias", "two"),
                bias_count=(
                    2 if plan["arguments"].get("combine_bias", "two") == "two" and r["op"] == "combine_weighted" else 0
                ),
                route_sha256=workload["route_sha256"],
                recv_max_over_mean=workload["recv_max_over_mean"],
                single_contribution_fraction=workload["single_contribution_fraction"],
                local_group_row_fraction=workload["local_group_row_fraction"],
                **r,
            )
            for r in summarize(records)
        )
        completed.append(case["name"])
    write_csv(root / "summary.csv", rows)
    write_csv(root / "samples.csv", raw_samples)
    write_csv(root / "kernels.csv", kernels)
    write_csv(root / "artifacts.csv", artifacts)
    write_json(
        root / "report.json",
        dict(
            passed=True,
            api=api,
            completed=completed,
            limits=limits,
            profile_sample_markers=plan["arguments"].get("profile_sample_markers", False),
            all_rank_sync_each_iteration=plan["arguments"].get("all_rank_sync_each_iteration", False),
            flush_l2_cache=plan["arguments"].get("flush_l2_cache", False),
            l2_flush_bytes=L2_CACHE_FLUSH_BYTES if plan["arguments"].get("flush_l2_cache", False) else 0,
            combine_bias=plan["arguments"].get("combine_bias", "two"),
            summary=rows,
            route_statistics=workloads,
            resolved_udma_policies=policies,
            effective_udma_configs=effective_configs,
        ),
    )
    for name, workload in workloads.items():
        print(
            "ROUTE_LOAD",
            name,
            json.dumps(
                {
                    k: workload[k]
                    for k in (
                        "route_sha256",
                        "recv_max_over_mean",
                        "single_contribution_fraction",
                        "local_group_row_fraction",
                        "rank_over_other_mean",
                        "group_over_other_mean",
                    )
                },
                sort_keys=True,
            ),
        )
    print(
        f"L2_CACHE_FLUSH enabled={plan['arguments'].get('flush_l2_cache', False)} "
        f"bytes={L2_CACHE_FLUSH_BYTES if plan['arguments'].get('flush_l2_cache', False) else 0}; "
        "before each full API call; excluded from all reported API times/bandwidth"
    )
    print(f"COMBINE_BIAS weighted={plan['arguments'].get('combine_bias', 'two')} unweighted=none")
    print(
        "Numerator: DeepEP-Ascend logical receive bytes INCLUDING self. "
        "Denominator: this implementation comm kernel (not identical official profiling)."
    )
    if api == "v1":
        print(
            "V1 combine uses a fused transfer+reduce kernel. Its comm/reduce-only fields are N/A; "
            "logical-fused GB/s INCLUDES reduce and is not official communication bandwidth."
        )
    columns = [
        "comm_us",
        "notify_us",
        "permute_us",
        "unpermute_us",
        "reduce_us",
        "official_logical_GBps",
        "remote_payload_GBps",
        "device_sum_us",
        "algorithm_device_sum_GBps",
    ]
    if api == "v1":
        columns += ["layout_us", "fused_combine_us", "combine_with_reduce_us", "logical_fused_combine_GBps"]
    print("rank (0=single rank, all=whole EP group) / case / operator / " + " / ".join(columns))
    for row in rows:
        if row["rank"] in (0, "all"):
            print(
                f"{row['rank']} / {row['case']} / {row['op']} / "
                + " / ".join("N/A" if row[k] is None else f"{row[k]:.3f}" for k in columns)
            )
    if policies:
        print_auto_summary(rows, plan["arguments"]["ep_size"], policies)
    print(f"REPORT_PASSED {root / 'report.json'}")


def print_auto_summary(rows, ep_size, policies):
    print("\nAUTO V2: logical GB/s per rank equivalent = whole-EP logical GB/s / EP; includes self.")
    print(
        "Bandwidth denominator is comm_us only; notify/reduce are separate. "
        "Times are mean of per-sample max-rank durations, in us; absent stages = 0."
    )
    for case, policy in policies.items():
        print("AUTO_POLICY", case, json.dumps(policy, sort_keys=True))
    print("case / operator / GBps_per_rank / comm_us / notify_us / reduce_us / layout_us / unpermute_us / permute_us")
    for row in rows:
        if row["rank"] != "all":
            continue
        bw = row["official_logical_GBps"]
        values = [None if bw is None else bw / ep_size] + [
            row[k] for k in ("comm_us", "notify_us", "reduce_us", "layout_us", "unpermute_us", "permute_us")
        ]
        print(
            f"{row['case']} / {row['op']} / "
            + " / ".join("N/A" if value is None else f"{value:.3f}" for value in values)
        )


def stop_child(child):
    """Only the process group created by this launcher; never match process names."""
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    # The group can still contain workers after its torchrun leader has exited.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()


def require_ready(peer, stage, error=None):
    if peer:
        peer.require_both(stage, error)
    elif error:
        raise RuntimeError(f"{stage}: {error}")


def run_case(args, case, path, environment, peer, *, entrypoint=None):
    command = worker_command(args, case, path, entrypoint=entrypoint)
    write_json(path / "command.json", dict(argv=command, started=time.time()))
    print(f"RUN {case['name']} node={args.node_rank} (log: {path / 'run.log'})", flush=True)
    child = None
    try:
        with (path / "run.log").open("w", encoding="utf-8") as log:
            error = None
            try:
                child = subprocess.Popen(
                    command, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            except Exception:
                error = traceback.format_exc()
            require_ready(peer, case["name"] + "/launch", error)
            started = time.monotonic()
            tick = 0
            while True:
                code = child.poll()
                state = dict(code=code, timed_out=time.monotonic() - started >= args.case_timeout)
                other = peer.exchange(f"{case['name']}/poll/{tick}", state) if peer else state
                if any(s["timed_out"] or s["code"] not in (None, 0) for s in (state, other)):
                    raise RuntimeError(f"case failed or timed out: local={state}, peer={other}")
                if code == 0 and other["code"] == 0:
                    break
                time.sleep(0.5)
                tick += 1
    except BaseException:
        if child is not None:
            stop_child(child)
        write_json(
            path / "launcher_exit.json",
            dict(
                code=None if child is None else child.returncode,
                error=traceback.format_exc(),
                ended=time.time(),
                suite_aborted=True,
            ),
        )
        raise
    write_json(path / "launcher_exit.json", dict(code=0, ended=time.time()))


def verify_devices(dist, args):
    from deep_ep._machine import physical_device

    try:
        physical = physical_device()
    except Exception as exc:
        physical = repr(exc)
    seen = [None] * args.ep_size
    dist.all_gather_object(seen, physical)
    expected = list(range(args.first_device, args.first_device + args.ep_size))
    if seen != expected:
        raise RuntimeError(f"Physical device mapping mismatch: expected {expected}, found {seen}")


def installed_jit():
    import deep_ep

    package = Path(deep_ep.__file__).resolve().parent
    info = package / "_build_info.json"
    if package == (REPO / "deep_ep").resolve() or not info.is_file():
        raise RuntimeError(f"Expected an installed wheel. Check PYTHONPATH and the active environment: {package}")
    build = json.loads(info.read_text(encoding="utf-8"))
    if build.get("dispatch_jit_enabled") is not True:
        raise RuntimeError(f"{package}: install with DEEPEP_DISPATCH_JIT=ON before running this check")
    mode = build["shmem"]["metadata_mode"]
    if mode not in ("fixed", "dynamic"):
        raise ValueError(f"Unexpected SHMEM metadata mode {mode!r}")
    return dict(package=str(package), mode=mode, build_sha256=file_identity(info)["sha256"])


def jit_plan(args, cases):
    build = installed_jit()
    boards = {}
    if args.expect_board is not None:
        from deep_ep._machine import board_id

        for device in range(args.first_device, args.first_device + args.ep_size):
            board = board_id(device)
            if board != args.expect_board:
                raise ValueError(f"Device {device}: expected {args.expect_board:#x}, got {board:#x}")
            boards[str(device)] = hex(board)
    print(f"JIT_WHEEL {build['mode']} {build['package']} boards={boards}", flush=True)
    # Each case gets a new torchrun group. Only the last one uses a different cache.
    first = cases[0]
    checks = [dict(first, phase="cold"), dict(first, phase="reload")]
    checks.extend(dict(item, phase="reuse") for item in cases[1:])
    checks.append(dict(first, phase="rebuild"))
    for i, item in enumerate(checks, 1):
        item["name"] = f"{i:02d}_{item['phase']}_{item['name']}"
    return checks, dict(build=build, boards=boards, results=[])


def jit_environment(environment, root, item):
    # No lookup in the user's normal cache, and no deletion of existing entries.
    cache = root / ("new-cache" if item["phase"] == "rebuild" else "shared-cache")
    if ":" in str(cache):
        raise ValueError("DeepJIT treats ':' as a cache search path separator. Choose another output path.")
    if item["phase"] in ("cold", "rebuild"):
        cache.mkdir(mode=0o700, exist_ok=False)
    return dict(
        environment,
        EP_DIRECT_JIT_CACHE_DIR=str(cache / "direct"),
        EP_JIT_CACHE_DIR=str(cache / "mesh"),
        EP_DIRECT_JIT_PRINT_COMPILER_COMMAND="1",
        EP_JIT_PRINT_COMPILER_COMMAND="1",
        EP_DIRECT_JIT_DUMP_ASM="0",
        EP_DIRECT_JIT_KERNEL_DEBUG_INFO="0",
        DEEPEP_CLOS_DISPATCH_DEVICE_TIMING="0",
    )


def udma_artifact(cache, mode):
    # Ignore lock files, compiler scratch files and the .committed access timestamp.
    entries = sorted(cache.glob("*/cache/*"))
    if len(entries) != 1 or entries[0].parent.parent.name != "direct":
        raise ValueError(f"Expected exactly one Direct cache entry, got {entries}")
    slot = entries[0]
    if not re.fullmatch(r"direct_dispatch_udma_kernel\.[A-Za-z0-9_]+", slot.name):
        raise ValueError(f"Unexpected JIT entry: {slot}")
    if not (slot / ".committed").is_file():
        raise ValueError(f"Incomplete JIT entry: {slot}")
    inputs = re.findall(r'#include\s+[<"](kernels/dispatch/[^>"]+)[>"]', (slot / "kernel.asc").read_text())
    if inputs != ["kernels/dispatch/dispatch_udma.cpp"]:
        raise ValueError(f"Unexpected Dispatch sources: {inputs}")
    binary = slot / ("kernel.so" if mode == "dynamic" else "kernel.o")
    artifact = file_identity(binary)
    if not artifact["size"]:
        raise ValueError(f"Empty JIT binary: {binary}")
    command = json.loads((slot / "meta.json").read_text())["command"]
    if "kernel.asc" not in command or binary.name not in command:
        raise ValueError(f"Unexpected compiler metadata in {slot}")
    return dict(slot=slot.name, **artifact, mtime_ns=binary.stat().st_mtime_ns, inode=binary.stat().st_ino)


def check_jit_case(root, case, environment, audit, world):
    folder = root / case["name"]
    build = audit["build"]
    cache = Path(environment["EP_DIRECT_JIT_CACHE_DIR"]).parent
    artifact = udma_artifact(cache, build["mode"])
    log = (folder / "run.log").read_text(encoding="utf-8", errors="replace")
    # Dynamic SHMEM also uses Bisheng at link time. Count only the source compilation.
    objects = re.findall(r"'kernel\.asc'\s+'-o'\s+'(kernel\.(?:rel|mixed)\.o)'", log)
    cold = case["phase"] in ("cold", "rebuild")
    expected = "kernel.mixed.o" if build["mode"] == "dynamic" else "kernel.rel.o"
    if objects != ([expected] if cold else []):
        raise ValueError(f"{case['name']}: unexpected compile commands {objects}. Inspect {folder / 'run.log'}")
    if audit["results"]:
        prior = audit["results"][0]["artifact"]
        if artifact["slot"] != prior["slot"] or (not cold and artifact != prior):
            raise ValueError(f"{case['name']}: cache key changed or binary was replaced on a hit")
    ranks = []
    for rank in range(world):
        path = folder / f"rank{rank}"
        precision = json.loads((path / "precision.json").read_text())
        record = json.loads((path / "jit_worker.json").read_text())
        if record["rank"] != rank or record["build"] != build or record["transport"] != "udma":
            raise ValueError(f"{path}: inconsistent wheel or transport")
        checks = ("passed", "fresh", "cached", "combine_unweighted", "combine_weighted")
        if not all(precision.get(key) is True for key in checks) or json.loads((path / "exit.json").read_text())["code"]:
            raise ValueError(f"{path}: incomplete accuracy run")
        ranks.append(record)
    result = dict(
        **case, compilations=len(objects), artifact=artifact, ranks=ranks,
        max_buffer_ms=max(r["buffer_ms"] for r in ranks),
        max_first_dispatch_ms=max(r["first_dispatch_ms"] for r in ranks),
    )
    audit["results"].append(result)
    write_json(root / "jit_check.json", dict(passed=False, **audit))
    print(f"JIT_CASE_OK {case['name']} compile={len(objects)} ranks={world} "
          f"buffer_ms={result['max_buffer_ms']:.3f} first_dispatch_ms={result['max_first_dispatch_ms']:.3f}",
          flush=True)


def launch(args, *, entrypoint=None):
    if os.name != "posix":
        raise RuntimeError("NPU execution requires Linux; --report-only is platform independent")
    if os.environ.get("SHMEM_UID_SESSION_ID"):
        raise RuntimeError("unset SHMEM_UID_SESSION_ID for automatic per-job UID endpoints")
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        raise RuntimeError("unset ASCEND_RT_VISIBLE_DEVICES; use local physical IDs via --first-device")

    def terminate(_signum, _frame):
        raise KeyboardInterrupt("benchmark interrupted")

    signal.signal(signal.SIGTERM, terminate)
    # Different output paths cannot accidentally create two benchmark suites in this checkout.
    import fcntl
    import tempfile
    import hashlib

    lock_name = hashlib.sha256(str(REPO).encode()).hexdigest()[:16]
    lock = open(Path(tempfile.gettempdir()) / f"deepep_bandwidth_{lock_name}.lock", "a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    args.output = args.output.resolve()
    if args.nnodes > 1:
        args.output = args.output / f"node{args.node_rank}"
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    from deep_ep import topk_idx_t

    cases = [
        dict(name=f"{dtype}_expand{expand}_aiv{aiv}", dtype=dtype, expand=expand, aiv=aiv)
        for dtype, expand, aiv in itertools.product(args.dtypes, args.expand, args.aiv)
    ]
    audit = None
    if getattr(args, "verify_jit", False):
        cases, audit = jit_plan(args, cases)
        write_json(args.output / "jit_check.json", dict(passed=False, **audit))
    api = getattr(args, "api", "v2")
    args.profile_sample_markers = True
    args.combine_notify = True
    args.all_rank_sync_each_iteration = api == "v2"
    plan = dict(
        format_version=2,
        api=api,
        cases=cases,
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        identity=git_identity(),
        topk_idx_bytes=torch.empty((), dtype=topk_idx_t).element_size(),
        limits=V1_LIMITS if api == "v1" else LIMITS,
    )
    plan["source_identity"] = content_identity(plan["identity"], REPO)
    write_json(args.output / "plan.json", plan)
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    peer = None
    try:
        if args.nnodes > 1:
            print(
                f"WAIT node={args.node_rank} run={args.run_id} coordinator={args.master_addr}:{args.master_port}",
                flush=True,
            )
            peer = PeerGroup.connect(
                args.master_addr, args.master_port, args.node_rank, args.rendezvous_timeout, args.nnodes
            )
            hello = dict(
                node_rank=args.node_rank,
                contract=suite_contract(args),
                source=plan["source_identity"],
                topk_idx_bytes=plan["topk_idx_bytes"],
            )
            hellos = peer.exchange_all("hello", hello)
            for node, other in enumerate(hellos):
                if other["node_rank"] != node:
                    raise ValueError("node identity mismatch")
                for key in ("contract", "source", "topk_idx_bytes"):
                    if json.dumps(hello[key], sort_keys=True) != json.dumps(other[key], sort_keys=True):
                        raise ValueError(f"node {node} {key} mismatch; no NPU job started")
            plans = peer.exchange_all("plan", plan)
            for node, other_plan in enumerate(plans):
                if node != args.node_rank:
                    write_json(
                        args.output / ("peer_plan.json" if node == 1 else f"peer_plan_node{node}.json"), other_plan
                    )
        for case in cases:
            path = args.output / case["name"]
            error = None
            try:
                path.mkdir()
                resource = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=30, check=True)
                (path / "resources.before.txt").write_text(resource.stdout, encoding="utf-8")
                check_idle(resource.stdout, args.first_device, local_world_size(args))
            except Exception:
                error = traceback.format_exc()
            # Both machines must be ready before either launches NPU workers.
            require_ready(peer, case["name"] + "/preflight", error)
            case_env = jit_environment(environment, args.output, case) if audit else environment
            run_case(args, case, path, case_env, peer, entrypoint=entrypoint)
            if audit:
                check_jit_case(args.output, case, case_env, audit, args.ep_size)
            if peer:
                peer.connection.settimeout(args.collection_timeout)
                error, manifest = None, None
                try:
                    start = args.node_rank * local_world_size(args)
                    manifest = collection_manifest(path, range(start, start + local_world_size(args)))
                except Exception:
                    error = traceback.format_exc()
                require_ready(peer, case["name"] + "/collection_ready", error)
                peer.collect(path, manifest, args.collection_timeout)
                peer.require_both(case["name"] + "/collected")
                peer.connection.settimeout(30)
        error = None
        if peer:
            peer.connection.settimeout(args.collection_timeout)
        try:
            if args.node_rank == 0 and not getattr(args, "precision_only", False):
                report(args.output)
        except Exception:
            error = traceback.format_exc()
        require_ready(peer, "final_report", error)
        write_json(
            args.output / "suite_exit.json", dict(code=0, completed=[c["name"] for c in cases], ended=time.time())
        )
        if audit:
            write_json(args.output / "jit_check.json", dict(passed=True, **audit))
            print(f"JIT_CHECK_PASSED {args.output / 'jit_check.json'}", flush=True)
        if args.node_rank != 0:
            print("SUITE_PASSED: node 0 has the complete report and copied raw artifacts", flush=True)
    except BaseException:
        write_json(args.output / "suite_exit.json", dict(code=1, traceback=traceback.format_exc(), ended=time.time()))
        raise
    finally:
        if peer:
            peer.close()
        lock.close()


if __name__ == "__main__":
    options = arguments()
    if options.report_only:
        report(options.report_only)
    elif options.worker:
        worker(options)
    else:
        launch(options)
