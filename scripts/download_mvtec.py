"""下载 MVTec-AD 到 data/mvtec_ad（HF 镜像 foersben/mvtec-ad），可重复运行、只补缺失文件。

对应 docs/阶段任务书/阶段0 任务 0.2。
说明：huggingface_hub.snapshot_download 在本机反复卡死（连接挂起、CPU 0%），
改为用 HF tree API 列文件 + 带超时的线程池直接下载（任务书允许的最小改动）。
"""
import json
import logging
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = "foersben/mvtec-ad"
CLASSES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
           "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
OUT = Path("data/mvtec_ad")
log = logging.getLogger("download")


def list_files() -> list[tuple[str, int]]:
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true&limit=1000"
    files = []
    while url:
        r = urllib.request.urlopen(url, timeout=30)
        for e in json.load(r):
            if e["type"] == "file" and (e["path"].split("/")[0] in CLASSES or e["path"] in ("license.txt", "readme.txt")):
                files.append((e["path"], e["size"]))
        link = r.headers.get("Link", "")
        url = link.split("<")[1].split(">")[0] if 'rel="next"' in link else None
    return files


def fetch(path: str, size: int, tries: int = 5) -> None:
    dst = OUT / path
    if dst.exists() and dst.stat().st_size == size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for i in range(tries):
        try:
            with urllib.request.urlopen(f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}", timeout=30) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
            if tmp.stat().st_size != size:
                raise IOError(f"size {tmp.stat().st_size} != {size}")
            tmp.replace(dst)
            return
        except Exception as e:  # noqa: BLE001
            log.warning("retry %s (%d): %r", path, i, e)
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed: {path}")


def main(workers: int) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    files = list_files()
    log.info("remote files: %d, total %.2f GB", len(files), sum(s for _, s in files) / 1e9)
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch, p, s) for p, s in files]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 200 == 0:
                log.info("%d/%d", done, len(files))
    log.info("DONE %d files", len(files))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
