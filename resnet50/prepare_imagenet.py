"""
Download ImageNet-1k (ILSVRC2012) and store it RESIZED, without ever keeping the tar files.

  * streams the archives from image-net.org and extracts on the fly (no 138 GB tar on disk)
  * resizes every image so that its SHORTER side is --size px (default 256; smaller images
    are kept as they are), saved as JPEG --quality (default 90)
  * train: data/imagenet256/train/<wnid>/*.JPEG   (one folder per class, as ImageFolder expects)
  * val:   data/imagenet256/val/<wnid>/*.JPEG     (sorted into class folders using the devkit)
  * resumable: every finished class gets a ".done" marker; after a crash or a dropped
    connection the download restarts at the first unfinished class (HTTP Range); if the
    server ignores Range it re-reads from the start but skips finished classes
  * prints the size used so far and a projection of the final size

Run it with nohup or tmux (it takes hours to days, mostly download time):

  nohup python prepare_imagenet.py --out ./data/imagenet256 > imagenet_prepare.log 2>&1 &

Then check:  python prepare_imagenet.py --out ./data/imagenet256 --check
Needs: requests, Pillow, scipy (for the devkit's meta.mat).
"""
import argparse
import io
import json
import os
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import requests

URLS = {
    "devkit": "https://image-net.org/data/ILSVRC/2012/ILSVRC2012_devkit_t12.tar.gz",
    "val": "https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar",
    "train": "https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_train.tar",
}
N_TRAIN, N_VAL, N_CLASSES = 1281167, 50000, 1000


# ---------------------------------------------------------------- image work (in worker processes)
def resize_and_save(data, path, size, quality):
    from PIL import Image
    img = Image.open(io.BytesIO(data))
    img = img.convert("RGB")  # a few ImageNet files are CMYK / grayscale / PNG
    w, h = img.size
    s = min(w, h)
    if s > size:
        r = size / s
        img = img.resize((max(1, round(w * r)), max(1, round(h * r))), Image.BICUBIC)
    tmp = path + ".tmp"
    img.save(tmp, "JPEG", quality=quality)
    os.replace(tmp, path)
    return os.path.getsize(path)


class Writer:
    """Bounded pool of resize jobs."""

    def __init__(self, workers, size, quality):
        self.pool = ProcessPoolExecutor(max_workers=workers)
        self.pending = set()
        self.limit = 8 * workers
        self.size, self.quality = size, quality
        self.bytes = 0
        self.count = 0

    def submit(self, data, path):
        while len(self.pending) >= self.limit:
            self._collect(FIRST_COMPLETED)
        self.pending.add(self.pool.submit(resize_and_save, data, path, self.size, self.quality))

    def _collect(self, how):
        done, self.pending = wait(self.pending, return_when=how)
        for f in done:
            self.bytes += f.result()  # re-raises worker errors
            self.count += 1

    def flush(self):
        if self.pending:
            self._collect("ALL_COMPLETED")

    def close(self):
        self.flush()
        self.pool.shutdown()


# ---------------------------------------------------------------- helpers
def open_stream(url, offset, verify):
    headers = {"Range": f"bytes={offset}-"} if offset > 0 else {}
    r = requests.get(url, stream=True, headers=headers, verify=verify, timeout=120)
    r.raise_for_status()
    if offset > 0 and r.status_code != 206:
        print("server ignored the resume request -> reading from the start, skipping finished classes",
              flush=True)
        offset = 0
    r.raw.decode_content = False
    return r, offset


def dir_size(path):
    tot = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            try:
                tot += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return tot


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def with_retries(fn, what, retries):
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"{what}: {type(e).__name__}: {e} -> retry {attempt}/{retries} in 60 s", flush=True)
            time.sleep(60)
    sys.exit(f"{what}: giving up after {retries} retries")


# ---------------------------------------------------------------- devkit: val labels
def val_labels(out, verify):
    """Returns {val image index (1-based): wnid}."""
    path = os.path.join(out, "val_labels.json")
    lab = load_json(path, None)
    if lab:
        return {int(k): v for k, v in lab.items()}
    import scipy.io
    print("downloading devkit", flush=True)
    r = requests.get(URLS["devkit"], verify=verify, timeout=120)
    r.raise_for_status()
    with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as t:
        meta = t.extractfile("ILSVRC2012_devkit_t12/data/meta.mat").read()
        gt = t.extractfile("ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt").read()
    synsets = scipy.io.loadmat(io.BytesIO(meta), squeeze_me=True)["synsets"]
    id2wnid = {int(s[0]): str(s[1]) for s in synsets if int(s[4]) == 0}  # leaf classes only
    ids = [int(x) for x in gt.decode().split()]
    lab = {i + 1: id2wnid[c] for i, c in enumerate(ids)}
    assert len(lab) == N_VAL and len(set(lab.values())) == N_CLASSES
    save_json(lab, path)
    return lab


# ---------------------------------------------------------------- val
def do_val(args, writer):
    root = os.path.join(args.out, "val")
    if os.path.exists(os.path.join(root, ".done")):
        print("val already done", flush=True)
        return
    lab = val_labels(args.out, not args.insecure)
    for w in set(lab.values()):
        os.makedirs(os.path.join(root, w), exist_ok=True)

    def run():
        r, _ = open_stream(URLS["val"], 0, not args.insecure)
        with r, tarfile.open(fileobj=r.raw, mode="r|") as t:
            for i, m in enumerate(t, 1):
                if not m.isfile():
                    continue
                idx = int(m.name.split("_")[-1].split(".")[0])
                dst = os.path.join(root, lab[idx], os.path.basename(m.name))
                data = t.extractfile(m).read()
                if not os.path.exists(dst):
                    writer.submit(data, dst)
                if i % 5000 == 0:
                    print(f"val {i}/{N_VAL}", flush=True)
        writer.flush()

    with_retries(run, "val", args.retries)
    n = sum(len(fs) for _, _, fs in os.walk(root))
    assert n == N_VAL, f"val has {n} images, expected {N_VAL}"
    open(os.path.join(root, ".done"), "w").close()
    print(f"val done: {n} images, {dir_size(root) / 2**30:.2f} GB", flush=True)


# ---------------------------------------------------------------- train
def do_train(args, writer):
    root = os.path.join(args.out, "train")
    os.makedirs(root, exist_ok=True)
    prog_path = os.path.join(root, "_progress.json")

    def n_done():
        return sum(os.path.exists(os.path.join(root, d, ".done")) for d in os.listdir(root)
                   if os.path.isdir(os.path.join(root, d)))

    if n_done() == N_CLASSES:
        print("train already done", flush=True)
        return
    t0 = time.time()

    def run():
        prog = load_json(prog_path, {"next_offset": 0})
        r, base = open_stream(URLS["train"], prog["next_offset"], not args.insecure)
        if base:
            print(f"resuming train at byte {base / 2**30:.1f} GB", flush=True)
        with r, tarfile.open(fileobj=r.raw, mode="r|") as outer:
            for m in outer:
                if not m.isfile() or not m.name.endswith(".tar"):
                    continue
                wnid = os.path.basename(m.name)[:-4]
                cdir = os.path.join(root, wnid)
                end = base + m.offset_data + ((m.size + 511) // 512) * 512
                if os.path.exists(os.path.join(cdir, ".done")):
                    continue  # finished earlier (stream is read past it)
                os.makedirs(cdir, exist_ok=True)
                with tarfile.open(fileobj=outer.extractfile(m), mode="r|") as inner:
                    for im in inner:
                        if im.isfile():
                            writer.submit(inner.extractfile(im).read(),
                                          os.path.join(cdir, os.path.basename(im.name)))
                writer.flush()
                open(os.path.join(cdir, ".done"), "w").close()
                save_json({"next_offset": end}, prog_path)
                k = n_done()
                if k % 10 == 0 or k == N_CLASSES:
                    used = dir_size(root) / 2**30
                    h = (time.time() - t0) / 3600
                    print(f"train {k}/{N_CLASSES} classes | {used:.1f} GB so far, "
                          f"projected ~{used * N_CLASSES / k:.0f} GB | {h:.1f} h", flush=True)

    with_retries(run, "train", args.retries)
    assert n_done() == N_CLASSES, f"only {n_done()} classes finished"


# ---------------------------------------------------------------- check
def check(out):
    ok = True
    for split, n_exp in (("train", N_TRAIN), ("val", N_VAL)):
        root = os.path.join(out, split)
        if not os.path.isdir(root):
            print(f"{split}: missing")
            ok = False
            continue
        classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        counts = {c: sum(f.endswith(".JPEG") for f in os.listdir(os.path.join(root, c))) for c in classes}
        n = sum(counts.values())
        tmp = sum(f.endswith(".tmp") for c in classes for f in os.listdir(os.path.join(root, c)))
        print(f"{split}: {len(classes)} classes, {n} images (expected {N_CLASSES} / {n_exp}), "
              f"min/max per class {min(counts.values(), default=0)}/{max(counts.values(), default=0)}, "
              f"{dir_size(root) / 2**30:.1f} GB" + (f", {tmp} leftover .tmp files" if tmp else ""))
        ok &= len(classes) == N_CLASSES and n == n_exp
    print("OK" if ok else "NOT COMPLETE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./data/imagenet256")
    ap.add_argument("--size", type=int, default=256, help="shorter side in px")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--splits", nargs="+", default=["val", "train"], choices=["val", "train"])
    ap.add_argument("--retries", type=int, default=50)
    ap.add_argument("--insecure", action="store_true",
                    help="skip TLS certificate checks (only if image-net.org's certificate fails)")
    ap.add_argument("--check", action="store_true", help="only count what is there")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.check:
        return check(args.out)
    if args.insecure:
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    save_json({"size": args.size, "quality": args.quality, "resize": "shorter side, bicubic, no upscaling"},
              os.path.join(args.out, "prepare_config.json"))
    writer = Writer(args.workers, args.size, args.quality)
    try:
        for split in args.splits:
            (do_val if split == "val" else do_train)(args, writer)
    finally:
        writer.close()
    check(args.out)


if __name__ == "__main__":
    main()
