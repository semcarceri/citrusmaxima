#!/usr/bin/env python3
"""Automated ptxas zero-spill and resource ratchet checker (stdlib only).

Parses `ptxas -v` / `-Xptxas=-O3,-v` build logs and enforces:
  * hard fail on any non-zero spill stores or spill loads;
  * optional `--require-records` fail when a log contains zero ptxas records;
  * optional baseline ratchet (`--write-baseline` / `--baseline`) that flags
    newly introduced/increased stack frames and unapproved register/shared
    memory regressions above `--max-reg-delta` / `--max-smem-delta`.

Safe to run on CPU-only hosts and in CI (Python 3.10+, no third-party deps).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

FUNC_RE = re.compile(r"ptxas\s+info\s*:\s*Function properties for\s+(\S+)")
STACK_RE = re.compile(
    r"^\s*(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*"
    r"(\d+)\s+bytes spill loads\s*$"
)
USED_RE = re.compile(r"ptxas\s+info\s*:\s*Used\s+(\d+)\s+registers\b(.*)$")
SMEM_RE = re.compile(r"\b(\d+)\s+bytes\s+smem\b")
CUMULATIVE_STACK_RE = re.compile(r"\b(\d+)\s+bytes\s+cumulative stack size\b")


@dataclass(frozen=True)
class KernelRecord:
    function: str
    stack_frame: int
    spill_stores: int
    spill_loads: int
    registers: int | None = None
    smem: int | None = None


@dataclass
class CheckResult:
    ok: bool
    failures: list[str]
    record_count: int
    unique_functions: int
    spill_functions: int
    nonzero_stack_functions: int
    total_spill_stores: int
    total_spill_loads: int
    total_spill_functions: int
    baseline_functions: int = 0
    new_functions: int = 0
    reg_regressions: int = 0
    smem_regressions: int = 0
    stack_regressions: int = 0


def parse_ptxas_log(text: str) -> list[KernelRecord]:
    """Parse ptxas -v function property and resource records from log text."""
    records: list[KernelRecord] = []
    pending_function: str | None = None
    pending_stack: tuple[int, int, int] | None = None

    def flush() -> None:
        nonlocal pending_function, pending_stack
        if pending_function is not None and pending_stack is not None:
            stack, stores, loads = pending_stack
            records.append(
                KernelRecord(
                    function=pending_function,
                    stack_frame=stack,
                    spill_stores=stores,
                    spill_loads=loads,
                )
            )
        pending_function = None
        pending_stack = None

    for line in text.splitlines():
        match = FUNC_RE.search(line)
        if match:
            flush()
            pending_function = match.group(1)
            pending_stack = None
            continue
        if pending_function is not None and pending_stack is None:
            match = STACK_RE.match(line)
            if match:
                pending_stack = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
                continue
        match = USED_RE.search(line)
        if match:
            registers = int(match.group(1))
            rest = match.group(2)
            smem_match = SMEM_RE.search(rest)
            smem = int(smem_match.group(1)) if smem_match else 0
            if pending_function is not None and pending_stack is not None:
                stack, stores, loads = pending_stack
                records.append(
                    KernelRecord(
                        function=pending_function,
                        stack_frame=stack,
                        spill_stores=stores,
                        spill_loads=loads,
                        registers=registers,
                        smem=smem,
                    )
                )
                pending_function = None
                pending_stack = None
            continue
    flush()
    return records


def aggregate_records(records: list[KernelRecord]) -> dict[str, KernelRecord]:
    """Collapse repeated symbol compilations to worst-case metrics per function."""
    aggregated: dict[str, KernelRecord] = {}
    for record in records:
        prev = aggregated.get(record.function)
        if prev is None:
            aggregated[record.function] = record
            continue
        registers = prev.registers
        if record.registers is not None:
            registers = record.registers if registers is None else max(registers, record.registers)
        smem = prev.smem
        if record.smem is not None:
            smem = record.smem if smem is None else max(smem, record.smem)
        aggregated[record.function] = KernelRecord(
            function=record.function,
            stack_frame=max(prev.stack_frame, record.stack_frame),
            spill_stores=max(prev.spill_stores, record.spill_stores),
            spill_loads=max(prev.spill_loads, record.spill_loads),
            registers=registers,
            smem=smem,
        )
    return aggregated


def make_baseline(records: list[KernelRecord]) -> dict:
    functions = aggregate_records(records)
    encoded = {}
    for name in sorted(functions):
        rec = functions[name]
        encoded[name] = {
            "stack_frame": rec.stack_frame,
            "spill_stores": rec.spill_stores,
            "spill_loads": rec.spill_loads,
            "registers": rec.registers,
            "smem": rec.smem,
        }
    return {
        "schema": 1,
        "generator": "scripts/check_ptxas_spills.py",
        "record_count": len(records),
        "unique_functions": len(functions),
        "functions": encoded,
    }


def load_baseline(path: Path) -> dict[str, KernelRecord]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise ValueError(f"unsupported baseline schema in {path}")
    raw_functions = data.get("functions")
    if not isinstance(raw_functions, dict):
        raise ValueError(f"baseline missing 'functions' object in {path}")
    functions: dict[str, KernelRecord] = {}
    for name, entry in raw_functions.items():
        if not isinstance(entry, dict):
            raise ValueError(f"invalid baseline entry for {name}")
        functions[name] = KernelRecord(
            function=name,
            stack_frame=int(entry.get("stack_frame", 0)),
            spill_stores=int(entry.get("spill_stores", 0)),
            spill_loads=int(entry.get("spill_loads", 0)),
            registers=None if entry.get("registers") is None else int(entry["registers"]),
            smem=None if entry.get("smem") is None else int(entry["smem"]),
        )
    return functions


def evaluate(
    records: list[KernelRecord],
    baseline: dict[str, KernelRecord] | None = None,
    *,
    require_records: bool = False,
    max_reg_delta: int = 0,
    max_smem_delta: int = 0,
    allow_new_functions: bool = False,
    max_details: int = 50,
) -> CheckResult:
    failures: list[str] = []
    if require_records and not records:
        failures.append("no ptxas records found (--require-records)")

    functions = aggregate_records(records)

    spill_functions = 0
    total_spill_stores = 0
    total_spill_loads = 0
    nonzero_stack_functions = 0
    for name in sorted(functions):
        rec = functions[name]
        total_spill_stores += rec.spill_stores
        total_spill_loads += rec.spill_loads
        if rec.stack_frame > 0:
            nonzero_stack_functions += 1
        if rec.spill_stores > 0 or rec.spill_loads > 0:
            spill_functions += 1
            if len(failures) < max_details:
                failures.append(
                    f"SPILL {name}: stack={rec.stack_frame} B, "
                    f"spill_stores={rec.spill_stores} B, spill_loads={rec.spill_loads} B"
                )

    new_functions = 0
    reg_regressions = 0
    smem_regressions = 0
    stack_regressions = 0
    baseline_functions = len(baseline) if baseline is not None else 0

    if baseline is not None:
        for name in sorted(functions):
            cur = functions[name]
            base = baseline.get(name)
            if base is None:
                new_functions += 1
                if cur.stack_frame > 0:
                    stack_regressions += 1
                    if len(failures) < max_details:
                        failures.append(
                            f"STACK {name}: new function has non-zero stack frame "
                            f"{cur.stack_frame} B (baseline absent)"
                        )
                if not allow_new_functions:
                    if len(failures) < max_details:
                        failures.append(
                            f"NEW {name}: function not in baseline "
                            f"(registers={cur.registers}, smem={cur.smem}); update baseline"
                        )
                continue

            if cur.stack_frame > base.stack_frame:
                stack_regressions += 1
                if len(failures) < max_details:
                    failures.append(
                        f"STACK {name}: stack frame regressed {base.stack_frame} B -> "
                        f"{cur.stack_frame} B"
                    )

            if cur.registers is not None and base.registers is not None:
                if cur.registers > base.registers + max_reg_delta:
                    reg_regressions += 1
                    if len(failures) < max_details:
                        failures.append(
                            f"REG {name}: registers regressed {base.registers} -> "
                            f"{cur.registers} (max delta {max_reg_delta})"
                        )

            if cur.smem is not None and base.smem is not None:
                if cur.smem > base.smem + max_smem_delta:
                    smem_regressions += 1
                    if len(failures) < max_details:
                        failures.append(
                            f"SMEM {name}: shared memory regressed {base.smem} B -> "
                            f"{cur.smem} B (max delta {max_smem_delta})"
                        )

    total_detail_failures = (
        spill_functions
        + (len(failures) if require_records and not records else 0)
        + stack_regressions
        + reg_regressions
        + smem_regressions
        + (new_functions if baseline is not None and not allow_new_functions else 0)
    )
    if len(failures) >= max_details and total_detail_failures > max_details:
        failures.append(f"... and {total_detail_failures - max_details} more failure(s)")

    ok = (
        not failures
        and spill_functions == 0
        and stack_regressions == 0
        and reg_regressions == 0
        and smem_regressions == 0
        and (allow_new_functions or baseline is None or new_functions == 0)
    )
    return CheckResult(
        ok=ok,
        failures=failures,
        record_count=len(records),
        unique_functions=len(functions),
        spill_functions=spill_functions,
        nonzero_stack_functions=nonzero_stack_functions,
        total_spill_stores=total_spill_stores,
        total_spill_loads=total_spill_loads,
        total_spill_functions=spill_functions,
        baseline_functions=baseline_functions,
        new_functions=new_functions,
        reg_regressions=reg_regressions,
        smem_regressions=smem_regressions,
        stack_regressions=stack_regressions,
    )


def print_result(result: CheckResult, label: str = "PTXAS_SPILL_CHECK") -> None:
    print(
        f"ptxas_spill_check: records={result.record_count} "
        f"unique_functions={result.unique_functions} "
        f"spill_functions={result.spill_functions} "
        f"spill_stores={result.total_spill_stores} B "
        f"spill_loads={result.total_spill_loads} B "
        f"nonzero_stack_functions={result.nonzero_stack_functions}"
    )
    if result.baseline_functions:
        print(
            f"ptxas_spill_ratchet: baseline_functions={result.baseline_functions} "
            f"new_functions={result.new_functions} "
            f"stack_regressions={result.stack_regressions} "
            f"reg_regressions={result.reg_regressions} "
            f"smem_regressions={result.smem_regressions}"
        )
    for line in result.failures:
        print(f"  {line}")
    if result.ok:
        print(
            f"{label}: PASS ({result.total_spill_stores} B spill stores / "
            f"{result.total_spill_loads} B spill loads across {result.record_count} records)"
        )
    else:
        print(f"{label}: FAIL ({len(result.failures)} reported issue(s))")


def _synthetic_log(entries: list[tuple[str, int, int, int, int, int]]) -> str:
    lines = []
    for name, stack, stores, loads, regs, smem in entries:
        lines.append(f"ptxas info    : Compiling entry function '{name}' for 'sm_86'")
        lines.append(f"ptxas info    : Function properties for {name}")
        lines.append(
            f"    {stack} bytes stack frame, {stores} bytes spill stores, {loads} bytes spill loads"
        )
        lines.append(
            f"ptxas info    : Used {regs} registers, used 0 barriers, {smem} bytes smem, 384 bytes cmem[0]"
        )
    return "\n".join(lines) + "\n"


def run_self_test() -> int:
    failures: list[str] = []

    def check(condition: bool, what: str) -> None:
        if not condition:
            failures.append(what)
            print(f"FAIL: {what}")

    clean_log = _synthetic_log(
        [
            ("kernel_clean_a", 0, 0, 0, 32, 128),
            ("kernel_clean_b", 0, 0, 0, 64, 0),
            ("kernel_clean_a", 0, 0, 0, 40, 128),  # duplicate -> worst-case reg 40
        ]
    )
    clean_records = parse_ptxas_log(clean_log)
    check(len(clean_records) == 3, "parse clean log yields 3 records")
    aggregated = aggregate_records(clean_records)
    check(len(aggregated) == 2, "aggregate yields 2 unique functions")
    check(aggregated["kernel_clean_a"].registers == 40, "aggregate takes worst-case registers")

    clean_result = evaluate(clean_records, require_records=True)
    check(clean_result.ok, "clean log passes")
    check(clean_result.record_count == 3, "clean record count")
    check(clean_result.total_spill_stores == 0 and clean_result.total_spill_loads == 0,
          "clean log zero spills")

    # Non-zero spill stores / loads hard-fail.
    spill_store_log = _synthetic_log([("kernel_spill_store", 0, 8, 0, 32, 0)])
    spill_store_result = evaluate(parse_ptxas_log(spill_store_log), require_records=True)
    check(not spill_store_result.ok, "spill store log fails")
    check(spill_store_result.spill_functions == 1, "spill store function counted")
    check("SPILL kernel_spill_store" in "\n".join(spill_store_result.failures),
          "spill store failure names kernel")

    spill_load_log = _synthetic_log([("kernel_spill_load", 0, 0, 16, 32, 0)])
    spill_load_result = evaluate(parse_ptxas_log(spill_load_log), require_records=True)
    check(not spill_load_result.ok, "spill load log fails")
    check(spill_load_result.total_spill_loads == 16, "spill load bytes counted")

    # Empty log requires --require-records to fail; clean empty without require ok.
    check(not evaluate([], require_records=True).ok, "empty log fails with require_records")
    check(evaluate([], require_records=False).ok, "empty log passes without require_records")

    # Baseline write/read roundtrip and ratchet checks.
    with tempfile.TemporaryDirectory(prefix="ptxas_spill_selftest_") as tmp:
        tmp_path = Path(tmp)
        baseline_path = tmp_path / "baseline.json"
        baseline_path.write_text(
            json.dumps(make_baseline(clean_records), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        baseline = load_baseline(baseline_path)
        check(len(baseline) == 2, "baseline contains 2 unique functions")
        check(evaluate(clean_records, baseline, require_records=True).ok,
              "clean log passes against saved baseline")

        # Newly introduced non-zero stack frame fails against baseline.
        new_stack_log = _synthetic_log(
            [
                ("kernel_clean_a", 16, 0, 0, 40, 128),
                ("kernel_clean_b", 0, 0, 0, 64, 0),
            ]
        )
        new_stack_result = evaluate(parse_ptxas_log(new_stack_log), baseline)
        check(not new_stack_result.ok, "new non-zero stack frame fails ratchet")
        check(new_stack_result.stack_regressions == 1, "stack regression counted")
        check("STACK kernel_clean_a" in "\n".join(new_stack_result.failures),
              "stack failure names kernel")

        # New function with non-zero stack frame also fails (even allowing new functions).
        new_func_stack_log = _synthetic_log(
            [
                ("kernel_clean_a", 0, 0, 0, 40, 128),
                ("kernel_clean_b", 0, 0, 0, 64, 0),
                ("kernel_new_stack", 8, 0, 0, 24, 0),
            ]
        )
        new_func_result = evaluate(
            parse_ptxas_log(new_func_stack_log), baseline, allow_new_functions=True
        )
        check(not new_func_result.ok, "new function with stack fails ratchet")
        check(new_func_result.stack_regressions == 1, "new function stack counted")
        check(not evaluate(parse_ptxas_log(new_func_stack_log), baseline).ok,
              "new function fails ratchet without allow_new_functions")

        # Register regression above delta fails; within delta passes.
        reg_log = _synthetic_log(
            [
                ("kernel_clean_a", 0, 0, 0, 48, 128),
                ("kernel_clean_b", 0, 0, 0, 64, 0),
            ]
        )
        reg_fail = evaluate(parse_ptxas_log(reg_log), baseline)
        check(not reg_fail.ok and reg_fail.reg_regressions == 1,
              "register regression fails ratchet")
        reg_within = evaluate(parse_ptxas_log(reg_log), baseline, max_reg_delta=8)
        check(reg_within.ok, "register increase within --max-reg-delta passes")
        reg_exceed = evaluate(parse_ptxas_log(reg_log), baseline, max_reg_delta=7)
        check(not reg_exceed.ok, "register increase above --max-reg-delta fails")

        # Shared-memory regression above delta fails; within delta passes.
        smem_log = _synthetic_log(
            [
                ("kernel_clean_a", 0, 0, 0, 40, 200),
                ("kernel_clean_b", 0, 0, 0, 64, 0),
            ]
        )
        smem_fail = evaluate(parse_ptxas_log(smem_log), baseline)
        check(not smem_fail.ok and smem_fail.smem_regressions == 1,
              "shared memory regression fails ratchet")
        smem_within = evaluate(parse_ptxas_log(smem_log), baseline, max_smem_delta=72)
        check(smem_within.ok, "smem increase within --max-smem-delta passes")
        smem_exceed = evaluate(parse_ptxas_log(smem_log), baseline, max_smem_delta=71)
        check(not smem_exceed.ok, "smem increase above --max-smem-delta fails")

        # Spills always hard-fail even if baseline is supplied.
        dirty_baseline_path = tmp_path / "dirty_baseline.json"
        dirty_baseline_path.write_text(
            json.dumps(make_baseline(parse_ptxas_log(spill_store_log)), indent=2) + "\n",
            encoding="utf-8",
        )
        dirty_baseline = load_baseline(dirty_baseline_path)
        check(not evaluate(parse_ptxas_log(spill_store_log), dirty_baseline).ok,
              "spill fails even against baseline")

    if failures:
        print(f"PTXAS_SPILL_TOOL_SELF_TEST: FAIL ({len(failures)} failures)")
        return 1
    print("PTXAS_SPILL_TOOL_SELF_TEST: PASS")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Check ptxas -v build logs for spills and resource ratchet regressions."
    )
    parser.add_argument("logs", nargs="*", help="ptxas -v build log file(s); '-' reads stdin")
    parser.add_argument("--require-records", action="store_true",
                        help="fail when no ptxas records are found")
    parser.add_argument("--write-baseline", metavar="JSON",
                        help="write aggregated per-function baseline JSON from the log(s)")
    parser.add_argument("--baseline", metavar="JSON",
                        help="compare against a saved per-function baseline JSON")
    parser.add_argument("--max-reg-delta", type=int, default=0,
                        help="allowed register increase over baseline (default 0)")
    parser.add_argument("--max-smem-delta", type=int, default=0,
                        help="allowed shared-memory byte increase over baseline (default 0)")
    parser.add_argument("--allow-new-functions", action="store_true",
                        help="do not fail on functions absent from baseline (stack still checked)")
    parser.add_argument("--self-test", action="store_true",
                        help="run built-in synthetic parser/ratchet tests and exit")
    args = parser.parse_args(argv[1:])

    if args.self_test:
        return run_self_test()

    if args.write_baseline and args.baseline:
        parser.error("--write-baseline and --baseline cannot be used together")
    if args.max_reg_delta < 0 or args.max_smem_delta < 0:
        parser.error("--max-reg-delta and --max-smem-delta must be >= 0")
    if not args.logs:
        parser.error("provide at least one ptxas log file (or --self-test)")

    texts: list[str] = []
    for log in args.logs:
        try:
            if log == "-":
                texts.append(sys.stdin.read())
            else:
                path = Path(log)
                if not path.is_file():
                    print(f"error: ptxas log not found: {log}", file=sys.stderr)
                    return 2
                texts.append(path.read_text(encoding="utf-8", errors="replace"))
        except OSError as exc:
            print(f"error: cannot read ptxas log {log}: {exc}", file=sys.stderr)
            return 2

    records: list[KernelRecord] = []
    for text in texts:
        records.extend(parse_ptxas_log(text))

    baseline: dict[str, KernelRecord] | None = None
    if args.baseline:
        try:
            baseline = load_baseline(Path(args.baseline))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"error: cannot load baseline {args.baseline}: {exc}", file=sys.stderr)
            return 2

    # Writing a baseline still validates zero spills and non-empty records.
    if args.write_baseline:
        result = evaluate(records, None, require_records=args.require_records)
        print_result(result)
        if not result.ok or not records:
            if not records:
                print("error: refusing to write an empty baseline", file=sys.stderr)
            return 1
        payload = make_baseline(records)
        Path(args.write_baseline).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"baseline written: {args.write_baseline} "
            f"({payload['unique_functions']} functions, {payload['record_count']} records)"
        )
        return 0

    result = evaluate(
        records,
        baseline,
        require_records=args.require_records,
        max_reg_delta=args.max_reg_delta,
        max_smem_delta=args.max_smem_delta,
        allow_new_functions=args.allow_new_functions,
    )
    print_result(result)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
