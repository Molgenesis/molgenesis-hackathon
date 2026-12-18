"""Report local GitHub release progress and a rolling ETA without contacting GitHub."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from statistics import median
import time

ROOT = Path(__file__).resolve().parents[1] / "results/site-upload"
OK = re.compile(r"(\S+) OK (\S+) SHA-256 ([a-f0-9]{64}) in ([0-9.]+)s")
SENDING = re.compile(r"Sending (\S+) \| ([0-9.]+)% \| ([0-9.]+) Mbps")


def snapshot(root, now=None):
    now = now or datetime.now()
    plan = {r["name"]: r for r in json.loads((root / "plan.json").read_text(encoding="utf-8-sig"))}
    status = (root / "progress.txt").read_text(encoding="utf-8-sig").splitlines()
    stamp, message = status[0].split(" | ", 1)
    age = (now-datetime.fromisoformat(stamp)).total_seconds()
    sent = SENDING.fullmatch(message)
    counts = [int(n) for n in re.findall(r"\d+", status[2])]
    full, total_full, packs, total_packs = counts
    lines = [status[1].split(" | ")[0], status[2], status[3]]
    if (root/"finished.json").is_file() or message.startswith("Complete"):
        return ["Complete", *lines]
    if (root/"PAUSE").exists():
        return ["Pause requested or in effect", *lines]
    if age > 180:
        return [f"No fresh update for {int(age//60)} min. Last event: {message}", *lines]
    lines.insert(0, message)
    if not sent:
        return lines
    history = []
    for line in (root/"upload.log").read_text(encoding="utf-8-sig").splitlines():
        if "Retry in " in line:
            history.clear()
        hit = OK.fullmatch(line)
        if not hit:
            continue
        end, name, sha, seconds = hit.groups()
        if name in plan and plan[name]["sha256"] == sha:
            history.append((datetime.fromisoformat(end), name, float(seconds)))
    history = [h for h in history[-12:] if now-h[0] <= timedelta(minutes=30)]
    if not history:
        return lines
    durations = []
    for prefix, remaining in (("MolGenesis_complex_", total_full-full), ("MolGenesis_sites_", total_packs-packs)):
        if not remaining:
            continue
        runs = [max(8., sec) for _, name, sec in history if name.startswith(prefix)]
        if not runs:
            return lines
        progress = float(sent.group(2))/100 if sent.group(1).startswith(prefix) else 0
        durations.append(median(runs) * max(0, remaining-progress))
    seconds = sum(durations)
    finish = now + timedelta(seconds=seconds)
    lines.append(f"Recent pace ({len(history)} verified files): ~{seconds/3600:.1f} h remaining, "
                 f"around {finish:%Y-%m-%d %H:%M} local if uninterrupted")
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--watch", action="store_true", help="Refresh every 10 seconds. Ctrl+C exits only the monitor.")
    args = parser.parse_args()
    try:
        while True:
            print("\n".join(snapshot(args.root)), flush=True)
            if not args.watch:
                break
            time.sleep(10)
    except KeyboardInterrupt:
        pass
