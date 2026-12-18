"""Tiny helpers so that single-machine scripts accept gs:// paths (they shell out to the gcloud CLI)."""
import os
import subprocess
import tempfile


def localize(pattern):
    """Return a local glob for ``pattern``; objects under gs:// are downloaded to a temporary directory first."""
    if not pattern.startswith("gs://"):
        return pattern
    target = tempfile.mkdtemp(prefix="btcx_in_")
    subprocess.run(["gcloud", "storage", "cp", pattern, target + "/"], check=True, stdout=subprocess.DEVNULL)
    return os.path.join(target, os.path.basename(pattern))


def output_dir(path):
    """Return (local directory to write to, final destination)."""
    if not path.startswith("gs://"):
        os.makedirs(path, exist_ok=True)
        return path, None
    return tempfile.mkdtemp(prefix="btcx_out_"), path.rstrip("/")


def publish(local_dir, destination):
    if destination:
        subprocess.run(["gcloud", "storage", "cp", "-r", local_dir + "/*", destination + "/"], check=True,
                       stdout=subprocess.DEVNULL)
