"""Run all videos in data/*.mp4 for regression and mirror_policy evaluation.

Uses reference mode (reembed_s=0, mirror_policy='always', same detection_frame_skip)
when no original-code baseline exists. Clearly labels reference-mode comparisons.
Does NOT modify pipeline behavior or config.json.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
EVENT_TIME_TOLERANCE_S = 0.25


def read_temp_c():
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return round(int(p.read_text().strip()) / 1000.0, 1)
    except Exception:
        return None


def read_avg_mhz():
    mhz = []
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("cpu MHz"):
                mhz.append(float(line.split(":")[1]))
    except Exception:
        return None
    return round(sum(mhz) / len(mhz), 0) if mhz else None


def cooldown(target_c=65.0, max_wait_s=45.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        temp = read_temp_c()
        if temp is None or temp < target_c:
            return temp
        time.sleep(2.0)
    return read_temp_c()


def read_events(out_dir):
    p = Path(out_dir) / "events.jsonl"
    if not p.exists():
        return []
    events = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return events


def compare_detailed(events, base_events, tol=EVENT_TIME_TOLERANCE_S):
    matched = 0
    missing = []
    extra = []
    for kind in ("entry", "exit"):
        a = sorted(float(e["video_time_s"]) for e in events if e.get("event") == kind)
        b = sorted(float(e["video_time_s"]) for e in base_events if e.get("event") == kind)
        used = set()
        for bt in b:
            best_i = None
            best_d = None
            for i, at in enumerate(a):
                if i in used:
                    continue
                d = abs(at - bt)
                if d <= tol and (best_d is None or d < best_d):
                    best_d = d
                    best_i = i
            if best_i is not None:
                used.add(best_i)
                matched += 1
            else:
                missing.append((kind, round(bt, 2)))
        for i, at in enumerate(a):
            if i not in used:
                extra.append((kind, round(at, 2)))
    return matched, missing, extra


def write_config(src_cfg, dst_path, **overrides):
    c = dict(src_cfg)
    c.update(overrides)
    dst_path.write_text(json.dumps(c, indent=2) + "\n")
    return dst_path


def run_eval(video, cfg_path, out_dir, save_baseline=None, baseline=None):
    cmd = [
        sys.executable,
        str(HERE / "eval.py"),
        "--source",
        str(video),
        "--config",
        str(cfg_path),
        "--out",
        str(out_dir),
    ]
    if save_baseline:
        cmd += ["--save-baseline", str(save_baseline)]
    if baseline:
        cmd += ["--baseline", str(baseline)]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    sc_path = Path(out_dir) / "scorecard.json"
    m_path = Path(out_dir) / "metrics.json"
    sc = json.loads(sc_path.read_text()) if sc_path.exists() else {}
    m = json.loads(m_path.read_text()) if m_path.exists() else {}
    return r.returncode, sc, m, read_events(out_dir), r.stdout + r.stderr


def write_markdown(rows, md_path, baseline_label):
    lines = [
        f"# All-Video Regression Results ({baseline_label})",
        "",
        "| Video | fps | Speedup | First / Last 10th | p50 / p95 ms | Peak MB (growth) | Entries | Exits | Visitors | Matched | Missing | Extra | Check | Temp C | MHz |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['video']} | {r['fps']} | {r['speedup']} | {r['first_tenth_fps']} / {r['last_tenth_fps']} "
            f"| {r['p50_ms']} / {r['p95_ms']} | {r['peak_mb']} ({r['growth_mb']}) "
            f"| {r['entries']} | {r['exits']} | {r['visitors']} "
            f"| {r['matched']} | {r['missing']} | {r['extra']} | {r['output_check']} | {r['temp_C']} | {r['avg_mhz']} |"
        )
    md_path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", help="Optional subset of video basenames in data/")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out-root", default="out_all")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--baselines-dir", default="baselines_ref")
    ap.add_argument("--reference-mode", action="store_true",
                    help="Build baselines with current code (reembed_s=0, mirror_policy='always'); NOT original code.")
    ap.add_argument("--mirror-sweep", action="store_true",
                    help="Also run active and every_k (k=2) interleaved per video into results/mirror_policy.csv.")
    ap.add_argument("--cooldown-c", type=float, default=65.0)
    ap.add_argument("--cooldown-max-s", type=float, default=45.0)
    args = ap.parse_args()

    cfg = json.loads((HERE / args.config).read_text())
    results_dir = HERE / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir = HERE / args.baselines_dir
    baselines_dir.mkdir(parents=True, exist_ok=True)
    out_root = HERE / args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    videos = sorted((HERE / "data").glob("*.mp4"))
    if args.videos:
        want = set(args.videos)
        videos = [v for v in videos if v.name in want]
    if not videos:
        sys.exit("no videos matched")

    ref_cfg = write_config(cfg, HERE / "config_ref.json", reembed_s=0.0, mirror_policy="always")
    always_cfg = write_config(cfg, HERE / "config_mirror_always.json", mirror_policy="always")
    active_cfg = write_config(cfg, HERE / "config_mirror_active.json", mirror_policy="active")
    everyk_cfg = write_config(cfg, HERE / "config_mirror_every_k.json", mirror_policy="every_k", mirror_k=2)

    baseline_label = "reference mode, not original code" if args.reference_mode else "original code"
    all_csv = results_dir / "all_videos.csv"
    all_md = results_dir / "all_videos.md"
    mp_csv = results_dir / "mirror_policy.csv"

    all_fields = [
        "video", "baseline_mode", "fps", "speedup", "first_tenth_fps", "last_tenth_fps",
        "p50_ms", "p95_ms", "peak_mb", "growth_mb", "growth_per_min_mb",
        "entries", "exits", "visitors", "matched", "missing", "extra",
        "mirror_calls", "empty_frames", "detect_calls",
        "output_check", "temp_C", "avg_mhz", "diffs",
    ]
    mp_fields = [
        "video", "policy", "fps", "mirror_calls", "empty_frames", "detect_calls",
        "events", "visitors", "matched", "missing", "extra", "output_check", "temp_C", "avg_mhz", "diffs",
    ]

    all_rows = []
    mp_rows = []
    any_fail = False

    with open(all_csv, "w", newline="") as f_all, open(mp_csv, "w", newline="") as f_mp:
        w_all = csv.DictWriter(f_all, fieldnames=all_fields)
        w_all.writeheader()
        w_mp = csv.DictWriter(f_mp, fieldnames=mp_fields)
        if args.mirror_sweep:
            w_mp.writeheader()

        for video in videos:
            stem = video.stem
            base_json = baselines_dir / f"{stem}.json"
            if args.reference_mode:
                temp = cooldown(args.cooldown_c, args.cooldown_max_s)
                print(f"[{video.name}] ref baseline (temp={temp}C)", flush=True)
                rc_b, sc_b, m_b, ev_b, out_b = run_eval(video, ref_cfg, out_root / f"ref_{stem}", save_baseline=base_json)
                if rc_b != 0 or not base_json.exists():
                    print(f"  REF FAILED rc={rc_b}", flush=True)
                    any_fail = True
                    continue

            base_events = json.loads(base_json.read_text())["events"] if base_json.exists() else []
            base_fps = json.loads(base_json.read_text())["scorecard"]["speed"]["fps"] if base_json.exists() else None

            # Interleave policies per video to balance thermal drift
            if args.mirror_sweep:
                policies = [("always", always_cfg), ("active", active_cfg), ("every_k", everyk_cfg)]
            else:
                policies = [("config", HERE / args.config)]

            for pol_name, pol_cfg in policies:
                temp = cooldown(args.cooldown_c, args.cooldown_max_s)
                mhz = read_avg_mhz()
                print(f"[{video.name}] policy={pol_name} (temp={temp}C, mhz={mhz})", flush=True)
                rc, sc, m, evs, log_txt = run_eval(video, pol_cfg, out_root / f"{pol_name}_{stem}", baseline=base_json)
                oc = sc.get("output_check", {})
                sp = sc.get("speed", {})
                lat = sc.get("latency_ms", {})
                mem = sc.get("memory_mb", {})
                matched, missing, extra = compare_detailed(evs, base_events)
                passed = (rc == 0) and bool(oc.get("passed"))
                if not passed or missing or extra:
                    if pol_name in ("always", "config"):
                        any_fail = True
                diffs_str = ""
                if missing or extra:
                    diffs_str = f"missing={missing};extra={extra}"
                entries = sum(1 for e in evs if e.get("event") == "entry")
                exits = sum(1 for e in evs if e.get("event") == "exit")
                visitors = len({e.get("face_id") for e in evs})
                fps = sp.get("fps")
                speedup_val = (
                    "n/a (reference mode)"
                    if args.reference_mode
                    else (round(fps / base_fps, 2) if fps and base_fps else "n/a")
                )

                if pol_name in ("always", "config"):
                    row = {
                        "video": video.name,
                        "baseline_mode": baseline_label,
                        "fps": fps,
                        "speedup": speedup_val,
                        "first_tenth_fps": sp.get("fps_first_tenth"),
                        "last_tenth_fps": sp.get("fps_last_tenth"),
                        "p50_ms": lat.get("p50"),
                        "p95_ms": lat.get("p95"),
                        "peak_mb": mem.get("peak"),
                        "growth_mb": mem.get("growth"),
                        "growth_per_min_mb": mem.get("growth_per_min"),
                        "entries": entries,
                        "exits": exits,
                        "visitors": visitors,
                        "matched": matched,
                        "missing": len(missing),
                        "extra": len(extra),
                        "mirror_calls": m.get("mirror_calls"),
                        "empty_frames": m.get("empty_frames"),
                        "detect_calls": m.get("detect_calls"),
                        "output_check": "PASS" if passed else "FAIL",
                        "temp_C": temp,
                        "avg_mhz": mhz,
                        "diffs": diffs_str,
                    }
                    all_rows.append(row)
                    w_all.writerow(row)
                    f_all.flush()
                    write_markdown(all_rows, all_md, baseline_label)

                if args.mirror_sweep:
                    mrow = {
                        "video": video.name,
                        "policy": pol_name,
                        "fps": fps,
                        "mirror_calls": m.get("mirror_calls"),
                        "empty_frames": m.get("empty_frames"),
                        "detect_calls": m.get("detect_calls"),
                        "events": len(evs),
                        "visitors": visitors,
                        "matched": matched,
                        "missing": len(missing),
                        "extra": len(extra),
                        "output_check": "PASS" if passed else "FAIL",
                        "temp_C": temp,
                        "avg_mhz": mhz,
                        "diffs": diffs_str,
                    }
                    mp_rows.append(mrow)
                    w_mp.writerow(mrow)
                    f_mp.flush()

    print(f"DONE: {len(all_rows)} videos, results in {all_csv} and {all_md}", flush=True)
    if args.mirror_sweep:
        print(f"mirror_policy results in {mp_csv}", flush=True)
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
