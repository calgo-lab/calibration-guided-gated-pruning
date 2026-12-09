"""
ImageNet-1k (ILSVRC2012) from Hugging Face (ILSVRC/imagenet-1k), stored RESIZED as image folders.

  * streams the dataset with the `datasets` library (nothing big is cached)
  * resizes every image so that its SHORTER side is --size px (default 256; smaller images
    are kept), JPEG --quality (default 90)
  * train: <out>/train/<wnid>/*.JPEG      val: <out>/val/<wnid>/*.JPEG
    (wnid folders from imagenet_class_index.json, so torchvision's ImageFolder gives the
     standard label order 0 = tench ... 999 = toilet tissue, as for the pretrained ResNet-50)
  * resumable: the dataset is processed file by file (its parquet files; each one is
    downloaded, converted and deleted again). Finished files are recorded in
    <out>/<split>/_done_parts.json and skipped after a restart; images that already
    exist are never converted twice. A complete split is skipped entirely.
  * prints the size used so far and a projection of the final size

Before the first run (once):
  1. accept the ImageNet terms on https://huggingface.co/datasets/ILSVRC/imagenet-1k
  2. create a read token at https://huggingface.co/settings/tokens
  3. export HF_TOKEN=hf_...        (or: huggingface-cli login)

Run (hours to days; use nohup or tmux):
  nohup python prepare_imagenet_hf.py --out ./data/imagenet256 --classes imagenet_class_index.json \
      --workers 4 > imagenet_prepare.log 2>&1 &
Check:
  python prepare_imagenet_hf.py --out ./data/imagenet256 --classes imagenet_class_index.json --check
"""
import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

N_EXPECTED = {"train": 1281167, "val": 50000}
HF_SPLIT = {"train": "train", "val": "validation"}
N_CLASSES = 1000


# ---------------------------------------------------------------- image work (worker processes)
def resize_and_save(data, path, size, quality):
    from PIL import Image
    img = Image.open(io.BytesIO(data)).convert("RGB")  # some files are CMYK / grayscale / PNG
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
    def __init__(self, workers, size, quality):
        self.pool = ProcessPoolExecutor(max_workers=workers)
        self.pending, self.limit = set(), 8 * workers
        self.size, self.quality = size, quality

    def submit(self, data, path):
        while len(self.pending) >= self.limit:
            self._collect(FIRST_COMPLETED)
        self.pending.add(self.pool.submit(resize_and_save, data, path, self.size, self.quality))

    def _collect(self, how):
        done, self.pending = wait(self.pending, return_when=how)
        for f in done:
            f.result()  # re-raise worker errors

    def flush(self):
        if self.pending:
            self._collect("ALL_COMPLETED")

    def close(self):
        self.flush()
        self.pool.shutdown()


# ---------------------------------------------------------------- helpers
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


def dir_size(path):
    tot = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            try:
                tot += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return tot


def count_images(root):
    return sum(sum(f.endswith(".JPEG") for f in fs) for _, _, fs in os.walk(root))


# ---------------------------------------------------------------- source: Hugging Face
def _token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or True


def hf_files_source(repo, split):
    """Preferred: the repo's parquet files, one file = one resumable part.
    Each file is downloaded, converted, and deleted again. Returns None if the
    repo has no parquet files for this split (then the streaming fallback is used)."""
    try:
        from huggingface_hub import HfApi, hf_hub_download
        import pyarrow.parquet as pq
    except ImportError:
        return None
    tok = _token()
    try:
        files = HfApi().list_repo_files(repo, repo_type="dataset", token=tok)
    except TypeError:
        files = HfApi().list_repo_files(repo, repo_type="dataset", use_auth_token=tok)
    except Exception as e:
        sys.exit(f"could not list {repo} ({type(e).__name__}: {e}).\n"
                 "Did you accept the terms on the dataset page and set HF_TOKEN?")
    prefixes = ("train",) if split == "train" else ("validation", "val")
    sel = sorted(f for f in files if f.endswith(".parquet")
                 and os.path.basename(f).lower().startswith(prefixes))
    if not sel:
        return None
    print(f"{split}: {len(sel)} parquet files in {repo}", flush=True)

    def it(name):
        try:
            p = hf_hub_download(repo, name, repo_type="dataset", token=tok)
        except TypeError:
            p = hf_hub_download(repo, name, repo_type="dataset", use_auth_token=tok)
        try:
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
                for im, lab in zip(batch.column("image").to_pylist(), batch.column("label").to_pylist()):
                    yield im["bytes"], lab, im.get("path")
        finally:  # keep the disk small: remove the downloaded file (link and blob)
            for q in {os.path.realpath(p), p}:
                try:
                    os.remove(q)
                except OSError:
                    pass
    return sel, it


def hf_stream_source(repo, split):
    """Returns (part names, iterate(name) -> yields (image_bytes, label, name_or_None))."""
    try:
        import datasets
    except ImportError:
        sys.exit("needs the `datasets` library: pip install datasets")
    tok = _token()  # True = use the token saved by `huggingface-cli login`
    try:
        try:
            ds = datasets.load_dataset(repo, split=HF_SPLIT[split], streaming=True, token=tok)
        except TypeError:  # older datasets versions
            ds = datasets.load_dataset(repo, split=HF_SPLIT[split], streaming=True, use_auth_token=tok)
    except Exception as e:
        sys.exit(f"could not open {repo} ({type(e).__name__}: {e}).\n"
                 "Did you accept the terms on the dataset page and set HF_TOKEN?")
    ds = ds.cast_column("image", datasets.Image(decode=False))  # raw bytes, decoded in the workers
    n = getattr(ds, "n_shards", None) or getattr(ds, "num_shards", None)
    if not n or not hasattr(ds, "shard"):
        print("this datasets version cannot split the stream -> one shard (resume restarts the split)",
              flush=True)

        def it_all(_):
            for ex in ds:
                yield ex["image"]["bytes"], ex["label"], ex["image"].get("path")
        return ["stream"], it_all

    def it(name):
        i = int(name.split("-")[1])
        for ex in ds.shard(num_shards=n, index=i):
            yield ex["image"]["bytes"], ex["label"], ex["image"].get("path")
    return [f"shard-{i}" for i in range(n)], it


def hf_source(repo, split):
    return hf_files_source(repo, split) or hf_stream_source(repo, split)


# ---------------------------------------------------------------- one split
def do_split(split, parts, iterate, wnids, args, writer):
    root = os.path.join(args.out, split)
    done_path = os.path.join(root, "_done_parts.json")
    os.makedirs(root, exist_ok=True)
    for w in wnids:
        os.makedirs(os.path.join(root, w), exist_ok=True)
    done = set(load_json(done_path, [])) & set(parts)
    todo = [p for p in parts if p not in done]
    if not todo:
        print(f"{split}: all {len(parts)} parts already done", flush=True)
        return
    t0, k0, n = time.time(), len(done), len(parts)
    print(f"{split}: {n} parts, {len(done)} already done", flush=True)
    for part in todo:
        tag = os.path.basename(part).split(".")[0]
        for attempt in range(1, args.retries + 1):
            try:
                for j, (data, label, name) in enumerate(iterate(part)):
                    base = os.path.basename(name) if name else f"{split}_{tag}_{j:06d}.JPEG"
                    if not base.endswith(".JPEG"):
                        base = os.path.splitext(base)[0] + ".JPEG"
                    dst = os.path.join(root, wnids[label], base)
                    if not os.path.exists(dst):  # already converted in an earlier run
                        writer.submit(data, dst)
                writer.flush()
                break
            except KeyboardInterrupt:
                raise
            except Exception as e:
                try:
                    writer.flush()  # finish what was already submitted
                except Exception:
                    pass
                print(f"{split} {part}: {type(e).__name__}: {e} -> retry {attempt}/{args.retries} in 60 s",
                      flush=True)
                time.sleep(60)
        else:
            sys.exit(f"{split} {part}: giving up")
        done.add(part)
        save_json(sorted(done), done_path)
        k = len(done)
        if k % args.report_every == 0 or k == n:
            used = dir_size(root) / 2**30
            hours = (time.time() - t0) / 3600
            eta = hours / (k - k0) * (n - k) if k > k0 else 0
            print(f"{split} {k}/{n} parts | {count_images(root)} images, {used:.1f} GB so far, "
                  f"projected ~{used * n / k:.0f} GB | {hours:.1f} h, ~{eta:.1f} h left", flush=True)


# ---------------------------------------------------------------- check
def check(out, wnids):
    ok = True
    for split, n_exp in N_EXPECTED.items():
        root = os.path.join(out, split)
        if not os.path.isdir(root):
            print(f"{split}: missing")
            ok = False
            continue
        counts = [sum(f.endswith(".JPEG") for f in os.listdir(os.path.join(root, w)))
                  if os.path.isdir(os.path.join(root, w)) else 0 for w in wnids]
        n = sum(counts)
        print(f"{split}: {sum(c > 0 for c in counts)} classes with images, {n} images (expected {n_exp}), "
              f"min/max per class {min(counts)}/{max(counts)}, {dir_size(root) / 2**30:.1f} GB")
        ok &= n == n_exp and min(counts) > 0
    print("OK" if ok else "NOT COMPLETE")
    return ok


def main(source=hf_source):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./data/imagenet256")
    ap.add_argument("--classes", default="imagenet_class_index.json",
                    help='{"0": ["n01440764", "tench"], ...} (standard torchvision order)')
    ap.add_argument("--repo", default="ILSVRC/imagenet-1k")
    ap.add_argument("--splits", nargs="+", default=["val", "train"], choices=["val", "train"])
    ap.add_argument("--size", type=int, default=256, help="shorter side in px")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=50)
    ap.add_argument("--report-every", type=int, default=5, help="progress line every N shards")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    idx = load_json(args.classes, None)
    if not idx or len(idx) != N_CLASSES:
        sys.exit(f"cannot read 1000 classes from {args.classes}")
    wnids = [idx[str(i)][0] for i in range(N_CLASSES)]
    assert wnids == sorted(wnids), "class index file is not in the standard (sorted wnid) order"
    os.makedirs(args.out, exist_ok=True)
    if args.check:
        return check(args.out, wnids)
    save_json({"repo": args.repo, "size": args.size, "quality": args.quality,
               "resize": "shorter side, bicubic, no upscaling"}, os.path.join(args.out, "prepare_config.json"))
    writer = Writer(args.workers, args.size, args.quality)
    try:
        for split in args.splits:
            root = os.path.join(args.out, split)
            if os.path.isdir(root) and count_images(root) == N_EXPECTED[split]:
                print(f"{split}: complete ({N_EXPECTED[split]} images) -> skipping", flush=True)
                continue
            parts, iterate = source(args.repo, split)
            do_split(split, parts, iterate, wnids, args, writer)
    finally:
        writer.close()
    check(args.out, wnids)


if __name__ == "__main__":
    main()
