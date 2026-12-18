"""The multi-scale playbook on several instruments, on one large node.

Submitted as a Dataproc job; everything runs on the driver. The one-minute bars with taker flow (rebuilt from
ticks by ``minute_bars_job.py``) are copied from the bucket; the job waits until every requested file is there.
Stage 1 (``analysis.playbook``) runs once per instrument, several at a time; stage 2 (``analysis.playbook_model``)
runs in three settings:

all           one model learns from every instrument and is judged on each of them
btc           the model learns from BTC alone and is judged on BTC
others_to_btc the model learns from every instrument except BTC and is judged on BTC, which it has never seen

    gcloud dataproc jobs submit pyspark playbook_job.py --py-files btcx.zip -- \\
        --minute gs://BUCKET/minute --inst BTC,ETH,SOL --out gs://BUCKET/playbook/first
"""
import argparse
import glob
import os
import subprocess
import sys
import threading
import time
import zipfile

WORK = "/var/tmp/playbook"


def find_code():
    for p in sys.path + glob.glob("*.zip"):
        if p.endswith("btcx.zip") and os.path.exists(p):
            return p
    raise SystemExit("btcx.zip is not on the path: %s" % sys.path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minute", required=True)
    ap.add_argument("--inst", required=True, help="short names, BTC first: BTC,ETH,SOL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", default="15,60,240")
    ap.add_argument("--years", default="2023,2024,2025,2026")
    ap.add_argument("--val-days", type=int, default=180)
    ap.add_argument("--settings", default="all,btc,others_to_btc")
    ap.add_argument("--wait-hours", type=float, default=6.0)
    ap.add_argument("--stages", default="reversal,features,models")
    ap.add_argument("--threads", type=int, default=6, help="the node is shared with other jobs")
    ap.add_argument("--kill-stale", action="store_true", help="stop model stages left behind by a cancelled job")
    ap.add_argument("--seeds", default="7,1,2")
    ap.add_argument("--reuse-features", action="store_true", help="take the features an earlier job left on this node")
    ap.add_argument("--new-top", type=int, default=40, help="setting new: how many unseen instruments, by turnover today")
    ap.add_argument("--wide-top", type=int, default=60, help="setting wide: how many instruments in all, by turnover today")
    args = ap.parse_args()
    insts = args.inst.split(",")
    if args.kill_stale:
        subprocess.run(["pkill", "-9", "-f", "analysis.playbook_model"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tag = "%d_%d" % (len(insts), os.getpid())
    code, data, feat, out = (os.path.join(WORK, tag, d) for d in ("code", "minute", "feat", "out"))
    for d in (code, data, feat, out):
        os.makedirs(d, exist_ok=True)
    with zipfile.ZipFile(find_code()) as z:
        z.extractall(code)
    env = dict(os.environ, PYTHONPATH=code, NUMBA_CACHE_DIR=os.path.join(WORK, tag, "numba"), PYTHONUNBUFFERED="1")
    log_path = os.path.join(out, "job.log" if "models" in args.stages else "job_%s.log" % args.stages.replace(",", "_"))
    log = open(log_path, "w")
    threads = min(args.threads, os.cpu_count() or 4)

    def say(text):
        line = "%s  %s" % (time.strftime("%H:%M:%S"), text)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    def upload(*paths):
        for p in paths:
            if os.path.exists(p):
                subprocess.run(["gcloud", "storage", "cp", "--quiet", p, args.out + "/"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def keep_log_fresh():
        while True:
            time.sleep(120)
            upload(log_path)

    threading.Thread(target=keep_log_fresh, daemon=True).start()
    say("node: %d cores, %d threads for the models; instruments %s" % (os.cpu_count() or 0, threads, insts))
    if args.reuse_features:
        need = ["names_%s.json" % k for k in insts] + ["X_%s_%s_short.npy" % (k, args.scales.split(",")[-1]) for k in insts]
        found = [d for d in sorted(glob.glob(os.path.join(WORK, "*", "feat")), key=os.path.getmtime, reverse=True)
                 if all(os.path.exists(os.path.join(d, f)) for f in need)]
        if found:
            feat = found[0]
            args.stages = ",".join(x for x in args.stages.split(",") if x == "models")
            say("features taken from %s" % feat)
        else:
            say("no earlier features on this node: building them")
    waited, missing = 0.0, insts
    while "features" in args.stages or "reversal" in args.stages:
        have = subprocess.run(["gcloud", "storage", "ls", args.minute.rstrip("/") + "/"], capture_output=True, text=True).stdout
        missing = [k for k in insts if "/%s-USDT-SWAP_1m.npz" % k not in have]
        if not missing or waited > args.wait_hours * 3_600:
            break
        time.sleep(60)
        waited += 60
    if missing and ("features" in args.stages or "reversal" in args.stages):
        say("gave up waiting for %s" % missing)
        insts = [k for k in insts if k not in missing]
    if "features" in args.stages or "reversal" in args.stages:
        for k in insts:
            subprocess.run(["gcloud", "storage", "cp", "--quiet", "%s/%s-USDT-SWAP_1m.npz" % (args.minute.rstrip("/"), k), data + "/"], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        say("copied the minute bars of %d instruments after waiting %.0f min" % (len(insts), waited / 60))

    stages = args.stages.split(",")
    rev = None
    if "reversal" in stages:
        rev = subprocess.Popen([sys.executable, "-m", "analysis.reversal_assets", "--raw", os.path.join(data, "*_1m.npz"),
                                "--out", os.path.join(out, "reversal_assets.json"), "--trades", os.path.join(out, "reversal_trades.parquet")],
                               env=env, cwd=code,
                               stdout=open(os.path.join(out, "reversal_assets.txt"), "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    queue, running = (list(insts) if "features" in stages else []), []
    while queue or running:
        while queue and len(running) < 4:
            k = queue.pop(0)
            p = subprocess.Popen([sys.executable, "-m", "analysis.playbook", "--raw", os.path.join(data, "%s-USDT-SWAP_1m.npz" % k), "--inst", k,
                                  "--scales", args.scales, "--model-scales", args.scales, "--save", feat,
                                  "--out", os.path.join(out, "playbook_%s.json" % k)], env=env, cwd=code, stdout=subprocess.DEVNULL,
                                 stderr=open(os.path.join(out, "features_%s.err" % k), "w"))
            running.append((k, p))
        for k, p in list(running):
            if p.poll() is not None:
                running.remove((k, p))
                err = open(os.path.join(out, "features_%s.err" % k)).read()[-600:] if p.returncode else ""
                say("   features %s: exit code %d after %.0f s %s" % (k, p.returncode, time.time() - t0, err))
                upload(os.path.join(out, "playbook_%s.json" % k))
        time.sleep(2)
    insts = [k for k in insts if os.path.exists(os.path.join(feat, "names_%s.json" % k))]
    if rev is not None:
        say("reversal on every instrument: exit code %d" % rev.wait())
        upload(os.path.join(out, "reversal_assets.json"), os.path.join(out, "reversal_assets.txt"), os.path.join(out, "reversal_trades.parquet"))
    if "models" not in stages:
        say("done")
        upload(log_path)
        return

    def run(name, *argv, module="analysis.playbook_model"):
        say("model %s: %s" % (name, " ".join(argv)))
        t1 = time.time()
        p = subprocess.Popen([sys.executable, "-m", module, *argv], env=env, cwd=code, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if "Warning" in line or line.strip() == "":
                continue
            say("   " + line.rstrip()[:400])
        say("model %s finished with exit code %d after %.0f s" % (name, p.wait(), time.time() - t1))
        upload(log_path, os.path.join(out, "playbook_model_%s.json" % name), os.path.join(out, "playbook_trades_%s.parquet" % name))

    common = ["--dir", feat, "--scales", args.scales, "--threads", str(threads), "--years", args.years, "--val-days", str(args.val_days), "--thin", "15:2",
              "--seeds", args.seeds]
    settings = args.settings.split(",")
    others = [k for k in insts if k != "BTC"]
    if "all" in settings and len(insts) > 1:
        run("all", *common, "--inst", ",".join(insts), "--out", os.path.join(out, "playbook_model_all.json"),
            "--trades", os.path.join(out, "playbook_trades_all.parquet"))
    if "btc" in settings and "BTC" in insts:
        run("btc", *common, "--inst", "BTC", "--out", os.path.join(out, "playbook_model_btc.json"),
            "--trades", os.path.join(out, "playbook_trades_btc.parquet"))
    if "others_to_btc" in settings and "BTC" in insts and others:
        run("others_to_btc", *common, "--inst", ",".join(insts), "--train", ",".join(others), "--judge", "BTC",
            "--out", os.path.join(out, "playbook_model_others_to_btc.json"), "--trades", os.path.join(out, "playbook_trades_others_to_btc.parquet"))
    if "live" in settings and len(insts) > 1:
        # the model the live monitor uses: no taker flow (exchange candles do not carry it), judged year by year like the others,
        # then fitted on everything
        final = os.path.join(out, "final")
        run("live", *common, "--inst", ",".join(insts), "--drop", "flow", "--final", final, "--save-walk", final,
            "--out", os.path.join(out, "playbook_model_live.json"), "--trades", os.path.join(out, "playbook_trades_live.parquet"))
        if os.path.isdir(final):
            subprocess.run(["gcloud", "storage", "cp", "--quiet", "--recursive", final, args.out + "/"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if "new" in settings:
        # the yearly models of the live setting, frozen, on instruments they never saw (bars from the exchange's candles)
        final = os.path.join(out, "final")
        if not os.path.exists(os.path.join(final, "walk.json")):
            os.makedirs(final, exist_ok=True)
            subprocess.run(["gcloud", "storage", "cp", "--quiet", args.out + "/final/*", final + "/"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        run("new", "--models", final, "--top", str(args.new_top), "--cache", os.path.join(WORK, "new_bars"), "--out", os.path.join(out, "playbook_model_new.json"),
            "--trades", os.path.join(out, "playbook_trades_new.parquet"), module="analysis.playbook_new")
    if "wide" in settings:
        # one model for many instruments, each scored only by models that saw neither it nor its year
        run("wide", "--top", str(args.wide_top), "--cache", os.path.join(WORK, "new_bars"), "--threads", str(threads), "--seeds", args.seeds,
            "--out", os.path.join(out, "playbook_model_wide.json"), "--trades", os.path.join(out, "playbook_trades_wide.parquet"),
            module="analysis.playbook_wide")
    say("done")
    upload(log_path)


if __name__ == "__main__":
    sys.exit(main())
