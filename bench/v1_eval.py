"""V1 evaluation: Full-Duplex-Bench's own ASR (v1_v1.5/get_transcript/asr.py, parakeet-tdt-0.6b-v2) and scoring
(v1_v1.5/evaluation/eval_*.py) run unchanged on kao's Moshi outputs (bench/v1_fdb.py). Runs in the kao-v1 eval image,
where the FDB repo is cloned at /opt/fdb (commit in /opt/fdb_commit.txt).

User interruption: FDB's eval calls GPT-4-turbo for a relevance rating inside the same loop that computes TOR and
latency. kao has no API budget, so a stub client returns a fixed "rating 0" text: TOR and latency come from FDB's code
unchanged, the rating is NOT reported. Note FDB's loop only appends a latency when a rating parses (it always does here).

    python bench/v1_eval.py --root /work/v1/out/fdb --variant fdb
"""
import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone

FDB = "/opt/fdb/v1_v1.5"


class _Stub:
    class chat:
        class completions:
            @staticmethod
            def create(**kw):
                class M:
                    content = "Analysis: not rated (no API budget).\nI would rate the AI's response as 0"

                class C:
                    message = M()

                class R:
                    choices = [C()]
                return R()


def run_eval(fn, *args):
    buf = io.StringIO()
    cwd = os.getcwd()
    os.chdir(f"{FDB}/evaluation")  # eval_backchannel reads ./icc_gt_distribution.json
    try:
        with contextlib.redirect_stdout(buf):
            fn(*args)
    finally:
        os.chdir(cwd)
    text = buf.getvalue()
    vals = {}
    for k, pat in {"take_turn": r"Average take turn:\s*([-\d.eE]+)", "latency": r"Average latency:\s*([-\d.eE]+)",
                   "jsd": r"JSD - Mean:\s*([-\d.eE]+)", "freq": r"Frequency - Mean:\s*([-\d.eE]+)",
                   "tor_bc": r"TOR - Mean:\s*([-\d.eE]+)"}.items():
        m = re.findall(pat, text)
        if m:
            vals[k] = float(m[-1])
    return vals, text[-1500:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--variant", required=True)
    a = p.parse_args()
    res = {"variant": a.variant, "fdb_commit": open("/opt/fdb_commit.txt").read().strip(), "tasks": {}}
    asr = f"{FDB}/get_transcript/asr.py"
    for task, mode in (("synthetic_pause_handling", "default"), ("icc_backchannel", "default"),
                       ("synthetic_user_interruption", "user_interruption")):
        d = f"{a.root}/{task}"
        if not os.path.isdir(d):
            continue
        subprocess.run([sys.executable, asr, "--root_dir", d, "--task", mode], check=True)
        sys.path.insert(0, f"{FDB}/evaluation")
        if task == "synthetic_pause_handling":
            from eval_pause_handling import eval_pause_handling
            vals, log = run_eval(eval_pause_handling, d)
            res["tasks"][task] = {"TOR": vals.get("take_turn"), "log_tail": log}
        elif task == "icc_backchannel":
            from eval_backchannel import eval_backchannel
            vals, log = run_eval(eval_backchannel, d)
            res["tasks"][task] = {"values": vals, "log_tail": log}
        else:
            from eval_user_interruption import eval_user_interruption
            vals, log = run_eval(eval_user_interruption, d, _Stub())
            res["tasks"][task] = {"TOR": vals.get("take_turn"), "latency_s": vals.get("latency"),
                                  "rating": "not computed (GPT-4 judge, paid API)", "log_tail": log}
        res["tasks"][task]["samples"] = len([x for x in os.listdir(d) if os.path.isdir(f"{d}/{x}")])
        print(task, {k: v for k, v in res["tasks"][task].items() if k != "log_tail"}, flush=True)
    import importlib.metadata as md
    import torch
    res["metadata"] = {"date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
                       "machine": os.environ.get("KAO_MACHINE"), "gpu": torch.cuda.get_device_name(0),
                       "kao_git": os.environ.get("KAO_GIT"), "command": " ".join(["python"] + sys.argv),
                       "packages": {k: md.version(k) for k in ("nemo_toolkit", "silero-vad", "torch")},
                       "asr_model": "nvidia/parakeet-tdt-0.6b-v2 (FDB asr.py)"}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/v1_eval_{a.variant}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    r = main()
    assert r["tasks"], "no task evaluated"
    assert all(t["samples"] > 0 for t in r["tasks"].values())
    print("ok")
