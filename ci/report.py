"""Turn a job's result directory into a Markdown summary, and stage the public artifact.

Only result.json, meta.json and log tails go public, after a scrub for anything that looks
like a host name, IP address or home directory.
"""

import json
import os
import pathlib
import re
import shutil
import sys

SCRUB = [
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<ip>"),
    (re.compile(r"/workspace/[^\s'\"]*"), "<path>"),
    (re.compile(r"/home/[^\s/]+"), "/home/<user>"),
    (re.compile(r"/tmp/tmp\.[A-Za-z0-9]+"), "/tmp/<dir>"),
]


def scrub(text: str) -> str:
    for rx, repl in SCRUB:
        text = rx.sub(repl, text)
    return text


def main(res_dir: str) -> None:
    res = pathlib.Path(res_dir)
    meta = json.loads((res / "meta.json").read_text()) if (res / "meta.json").exists() else {}
    result = json.loads((res / "result.json").read_text()) if (res / "result.json").exists() else {"steps": {}}
    icon = {"pass": "✅", "fail": "❌", "skip": "⏭️", "absent": "—", "expected-fail": "⚠️ expected fail"}
    print(f"### {meta.get('arch', result.get('arch', '?'))} / {meta.get('line', '?')}\n")
    print(f"upstream base `{meta.get('base_sha', '?')}`" + (f", PRs applied: {' '.join(meta['prs'])}" if meta.get("prs") else "") + f", {meta.get('utc', '')}\n")
    steps = apply_expected(result.get("steps", {}), meta.get("line", ""))
    if is_skipped(steps):
        print("**SKIPPED: nothing was tested in this run** (see the step details below).\n")
    elif any(v.get("status") == "expected-fail" for v in steps.values()):
        print("**EXPECTED FAIL: a known upstream failure stopped this run; not counted as red** (see below).\n")
    print("| step | status | detail |\n|---|---|---|")
    for k, v in steps.items():
        print(f"| {k} | {icon.get(v['status'], v['status'])} | {scrub(v.get('detail', ''))} |")
    pub = res / "public"
    pub.mkdir(parents=True, exist_ok=True)
    for name in ("meta.json", "result.json"):
        if (res / name).exists():
            (pub / name).write_text(scrub((res / name).read_text()))
    if (res / "logs").is_dir():
        (pub / "logs").mkdir(exist_ok=True)
        for f in (res / "logs").iterdir():
            (pub / "logs" / f.name).write_text(scrub(f.read_text(errors="replace")))


# Known upstream failures, reported as "expected-fail" instead of red. Each entry is narrow: one line, one step, one
# error text. If the step passes, or fails with any other error, it counts normally again with no edit needed here.
EXPECTED_FAIL = [
    # main's python/sglang/kernels/aot/setup_rocm.py accepts only gfx942/gfx950/gfx1250. Upstream gates RDNA on main
    # until it has RDNA CI (sgl-project/sglang#57028). amd_march carries the RDNA targets and is the real signal.
    {"line": "main", "step": "kernel_build", "detail": "Unsupported GPU architecture",
     "why": "upstream RDNA allowlist"},
]


def apply_expected(steps: dict, line: str) -> dict:
    """Return a copy of steps with matching known upstream failures marked status=expected-fail."""
    out = {k: dict(v) for k, v in steps.items()}
    for e in EXPECTED_FAIL:
        v = out.get(e["step"])
        if line == e["line"] and v and v.get("status") == "fail" and e["detail"] in v.get("detail", ""):
            v["status"] = "expected-fail"
            v["detail"] = f"expected fail ({e['why']}): " + v.get("detail", "")
    return out


def is_skipped(steps: dict) -> bool:
    """True when no step passed or failed, e.g. the run was skipped because no GPU was free."""
    return bool(steps) and all(v.get("status") in ("skip", "absent") for v in steps.values())


def verdict(res_dir: str) -> int:
    """Exit non-zero if any step failed, so the badge shows the state of the line under test.

    A run in which nothing was tested is reported as "skipped" rather than as a pass: a warning
    annotation, plus status=skipped in $GITHUB_OUTPUT when present. GitHub Actions has no neutral
    exit code for a step, so the exit status stays 0; a capacity skip shouldn't turn the badge red.
    A known upstream failure (EXPECTED_FAIL) is reported as status=expected-fail with a notice, exit 0.
    """
    p = pathlib.Path(res_dir) / "result.json"
    steps = json.loads(p.read_text()).get("steps", {}) if p.exists() else {"result": {"status": "fail"}}
    m = pathlib.Path(res_dir) / "meta.json"
    steps = apply_expected(steps, json.loads(m.read_text()).get("line", "") if m.exists() else "")
    failed = [k for k, v in steps.items() if v.get("status") == "fail"]
    expected = [k for k, v in steps.items() if v.get("status") == "expected-fail"]
    status = "fail" if failed else ("expected-fail" if expected else ("skipped" if is_skipped(steps) else "pass"))
    print("failed steps: " + (", ".join(failed) if failed else "none"))
    if status == "skipped":
        why = "; ".join(f"{k}: {v.get('detail', '')}" for k, v in steps.items())
        why = scrub(why).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::warning title=RDNA CI skipped::nothing was tested ({why})")
    if status == "expected-fail":
        why = "; ".join(f"{k}: {steps[k].get('detail', '')}" for k in expected)
        why = scrub(why).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::notice title=RDNA CI expected fail::{why}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"status={status}\n")
    print(f"status: {status}")
    return 1 if failed else 0


if __name__ == "__main__":
    if sys.argv[1] == "--verdict":
        sys.exit(verdict(sys.argv[2]))
    main(sys.argv[1])
