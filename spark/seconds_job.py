"""The second-level study on the full tick history, on one large node.

Submitted as a Dataproc job; everything runs on the driver. The daily tick reductions are copied from the
bucket to the node's disk, then the stages run one after another, each a module of ``analysis``:

features   decision points, features (with order flow) and outcomes for every second of the history
cues       the model-free count of what follows a fast move
model      the walk-forward models and the trading tests, with and without the long-horizon features
exits      following fast moves and leaving when they weaken, for every start and for the model's picks
seq        a convolutional network on the raw second and minute series (asked for with --stages seq)
revflow    the reversal candidates joined to the second-level features at that moment (--stages revflow)

Every report and the running log are uploaded to the bucket as soon as they exist, so a stage that fails
does not take the earlier ones with it.

    gcloud dataproc jobs submit pyspark seconds_job.py --py-files btcx.zip -- \
        --ticks gs://BUCKET/ticks --out gs://BUCKET/seconds/5y
"""
import argparse
import glob
import os
import subprocess
import sys
import threading
import time
import zipfile

WORK = "/var/tmp/seconds"


def find_code():
    for p in sys.path + glob.glob("*.zip"):
        if p.endswith("btcx.zip") and os.path.exists(p):
            return p
    raise SystemExit("btcx.zip is not on the path: %s" % sys.path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--last-days", type=int, default=0, help="only the most recent days (a quick test)")
    ap.add_argument("--grid", type=int, default=30)
    ap.add_argument("--block", type=int, default=180)
    ap.add_argument("--first-test", type=float, default=0.3)
    ap.add_argument("--val-days", type=int, default=30)
    ap.add_argument("--bagging", type=float, default=0.3)
    ap.add_argument("--targets", default="t6,d6,t12,w")
    ap.add_argument("--stages", default="features,cues,model,exits,model_short")
    ap.add_argument("--after", default="", help="wait until this file exists on the node (the last report of an earlier job)")
    ap.add_argument("--tag", default="", help="suffix for the model report of this job, so that it does not replace an earlier one")
    args = ap.parse_args()

    if args.after:
        waited = 0
        while not os.path.exists(args.after) and waited < 6 * 3_600:      # give up waiting after six hours
            time.sleep(30)
            waited += 30
        time.sleep(60)
    else:
        for stale in ("analysis.seconds_", "models.seconds_"):      # stages of a job that was cancelled keep running
            subprocess.run(["pkill", "-9", "-f", stale], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    code, data, sec, out = (os.path.join(WORK, d) for d in ("code", "ticks", "sec", "out"))
    for d in (code, data, sec, out):
        os.makedirs(d, exist_ok=True)
    with zipfile.ZipFile(find_code()) as z:
        z.extractall(code)
    env = dict(os.environ, PYTHONPATH=code, NUMBA_CACHE_DIR=os.path.join(WORK, "numba"), PYTHONUNBUFFERED="1")
    log_path = os.path.join(out, "job_%s.log" % args.stages.replace(",", "_")[:40]) if args.after else os.path.join(out, "job.log")
    log = open(log_path, "w")
    threads = os.cpu_count() or 4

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

    def run(name, module, *argv):
        say("stage %s: %s %s" % (name, module, " ".join(argv)))
        t0 = time.time()
        p = subprocess.Popen([sys.executable, "-m", module, *argv], env=env, cwd=code, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if "Warning" in line or line.strip() == "":
                continue
            say("   " + line.rstrip())
        code_ = p.wait()
        say("stage %s finished with exit code %d after %.0f s" % (name, code_, time.time() - t0))
        upload(log_path)
        return code_ == 0

    stages = args.stages.split(",")
    say("node: %d cores, python %s" % (threads, sys.version.split()[0]))
    if "features" in stages:
        t0 = time.time()
        subprocess.run(["gcloud", "storage", "cp", "--quiet", args.ticks.rstrip("/") + "/*.npz", data + "/"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        say("copied %d tick files in %.0f s" % (len(glob.glob(data + "/*.npz")), time.time() - t0))
        extra = ["--last-days", str(args.last_days)] if args.last_days else []
        if not run("features", "analysis.seconds_features", "--ticks", data + "/*.npz", "--out", sec, "--grid", str(args.grid), "--parallel", *extra):
            raise SystemExit(1)
        upload(os.path.join(sec, "info.json"))
    if "cues" in stages:
        run("cues", "analysis.seconds_cues", "--dir", sec, "--out", os.path.join(out, "seconds_cues.json"))
        upload(os.path.join(out, "seconds_cues.json"))
    common = ["--dir", sec, "--first-test", str(args.first_test), "--block", str(args.block), "--val-days", str(args.val_days),
              "--threads", str(threads), "--bagging", str(args.bagging), "--targets", args.targets]
    if "model" in stages:
        tag = "_" + args.tag if args.tag else ""
        run("model", "analysis.seconds_model", *common, "--out", os.path.join(out, "seconds_model%s.json" % tag),
            "--save", os.path.join(out, "seconds_pred%s.parquet" % tag))
        upload(os.path.join(out, "seconds_model%s.json" % tag), os.path.join(out, "seconds_pred%s.parquet" % tag))
    if "exits" in stages:
        run("exits", "analysis.seconds_exits", "--dir", sec, "--pred", os.path.join(out, "seconds_pred.parquet"),
            "--out", os.path.join(out, "seconds_exits.json"))
        upload(os.path.join(out, "seconds_exits.json"))
    if "model_short" in stages:
        run("model_short", "analysis.seconds_model", *common, "--drop-long", "--out", os.path.join(out, "seconds_model_short.json"))
        upload(os.path.join(out, "seconds_model_short.json"))
    if "revflow" in stages:
        run("revflow", "analysis.reversal_flow", "--dir", sec, "--out", os.path.join(out, "reversal_candidates.parquet"))
        upload(os.path.join(out, "reversal_candidates.parquet"))
    if "seq" in stages:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not glob.glob(data + "/*.npz"):
            subprocess.run(["gcloud", "storage", "cp", "--quiet", args.ticks.rstrip("/") + "/*.npz", data + "/"], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        extra = ["--last-days", str(args.last_days)] if args.last_days else []
        run("seq", "models.seconds_seq", "--ticks", data + "/*.npz", "--dir", sec, "--out", os.path.join(out, "seconds_seq.json"),
            "--save", os.path.join(out, "seconds_seq_pred.parquet"), *extra)
        upload(os.path.join(out, "seconds_seq.json"), os.path.join(out, "seconds_seq_pred.parquet"))
    say("all stages done")
    upload(log_path)


if __name__ == "__main__":
    main()
