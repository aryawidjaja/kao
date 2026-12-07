"""THEval (arXiv 2511.04520, github Newbyl/THEval, Apache-2.0) on one F1 set, inside the kao-f1 THEval image where the
repo is cloned at /opt/theval with its pinned requirements and external models (FaceXFormer, AdaFace).

Runs the eight metric scripts unchanged on the set's clips (real = the 100 Hallo3 clips with their own audio, which
gives the GT row for this dataset, as the README says to do on a new dataset; a..d = kao configs, see
bench/modal_f1.py), then reads each aggregate with theval.collect.extract_summary_value. Final score per config:
mean over metrics of 1 - |m - GT| / |GT| (theval.scoring, README), computed in bench/f1_report.py.

    python bench/f1_theval.py a
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

TH = "/opt/theval"
SCRIPTS = {
    "Global aesthetic": "Video_Quality/global_aesthetic.py", "Mouth quality": "Video_Quality/mouth_quality.py",
    "Face quality": "Video_Quality/face_quality.py", "Lip dynamics": "Naturalness/lip_dynamics.py",
    "Head motion dynamics": "Naturalness/head_motion_dynamics.py",
    "Eyebrow dynamics": "Naturalness/eyebrow_dynamics.py",
    "Silent lip stability": "Synchronization/silent_lip_stability.py", "Lip sync": "Synchronization/lip_sync.py",
}


def main(which):
    sys.path.insert(0, TH)
    from theval.collect import extract_summary_value
    man = json.load(open("/work/f1/manifest.json"))["ids"]
    paths = [r["real"] if which == "real" else f"/work/f1/gen/{which}/{r['id']}.mp4" for r in man]
    paths = [p for p in paths if os.path.exists(p)]
    out_dir = f"/work/f1/theval/{which}"
    os.makedirs(out_dir, exist_ok=True)
    lst = f"{out_dir}/videos.txt"
    open(lst, "w").write("\n".join(paths) + "\n")
    res = {"set": which, "clips": len(paths), "metrics": {}, "errors": {}, "seconds": {}}
    for name, script in SCRIPTS.items():
        dst = f"{out_dir}/{os.path.basename(script)[:-3]}.csv"
        t = time.time()
        if not os.path.exists(dst):
            r = subprocess.run([sys.executable, script, "--video_txt", lst, "--output_txt", dst], cwd=TH,
                               capture_output=True, text=True)
            if r.returncode != 0:
                res["errors"][name] = (r.stdout[-800:] + r.stderr[-1500:])
                print(name, "FAILED", r.stderr[-800:], flush=True)
                continue
        res["seconds"][name] = time.time() - t
        try:
            res["metrics"][name] = extract_summary_value(name, dst)
        except Exception as e:
            res["errors"][name] = repr(e)
        print(which, name, res["metrics"].get(name), f"{res['seconds'][name]:.0f} s", flush=True)
    res["metadata"] = {"date_wib": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
                       "machine": os.environ.get("KAO_MACHINE"), "kao_git": os.environ.get("KAO_GIT"),
                       "theval_commit": open("/opt/theval_commit.txt").read().strip(),
                       "command": " ".join(["python"] + sys.argv)}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/f1_theval_{which}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    assert r["clips"] >= 95, r["clips"]
    assert not r["errors"], r["errors"]
    print("ok")
