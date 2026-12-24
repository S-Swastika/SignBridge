"""Download additional open-access ISL word datasets under datasets/raw/."""
from __future__ import annotations

import csv
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[2]
VIDIT_DIR = ROOT / "datasets" / "raw" / "isl_isolated_40words"
ISL500_DIR = ROOT / "datasets" / "raw" / "isl500"

VIDIT_BASE = "https://huggingface.co/datasets/vidit031/isl-isolated-40words/resolve/main"
ISL500_BASE = "https://huggingface.co/datasets/ISL500/ISL-DATA/resolve/main"
_THREAD_LOCAL = threading.local()
_RATE_LOCK = threading.Lock()
_RESUME_AT = 0.0


def _session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
        session.mount("https://", adapter)
        session.headers.update({"User-Agent": "SignBridge-DatasetFetcher/1.0"})
        _THREAD_LOCAL.session = session
    return session


def _wait_if_rate_limited() -> None:
    while True:
        with _RATE_LOCK:
            delay = _RESUME_AT - time.monotonic()
        if delay <= 0:
            return
        time.sleep(min(delay, 5.0))


def _set_rate_limit_pause(seconds: float) -> None:
    global _RESUME_AT
    with _RATE_LOCK:
        target = time.monotonic() + max(5.0, seconds)
        if target > _RESUME_AT:
            _RESUME_AT = target
            print(f"[rate-limit] Pausing downloads for {seconds:.0f}s to respect Hugging Face quota...", flush=True)


def fetch_bytes(url: str, timeout: int = 30, max_attempts: int = 6) -> bytes:
    for attempt in range(max_attempts):
        _wait_if_rate_limited()
        resp = _session().get(url, timeout=timeout)
        if resp.status_code == 429:
            rl = resp.headers.get("RateLimit", "")
            match = re.search(r"t=(\d+)", rl)
            wait_s = float(match.group(1)) + 2.0 if match else 30.0 * (attempt + 1)
            _set_rate_limit_pause(wait_s)
            continue
        resp.raise_for_status()
        return resp.content
    raise RuntimeError(f"Exceeded retry limit for {url}")


def download_if_missing(url: str, dest: Path) -> tuple[str, bool, str | None]:
    if dest.is_file() and dest.stat().st_size > 0:
        return str(dest), False, None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        data = fetch_bytes(url)
        tmp.write_bytes(data)
        tmp.replace(dest)
        return str(dest), True, None
    except Exception as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return str(dest), False, str(exc)


def download_vidit40(workers: int = 8) -> None:
    VIDIT_DIR.mkdir(parents=True, exist_ok=True)
    for meta in ("README.md", "metadata.csv"):
        download_if_missing(f"{VIDIT_BASE}/{meta}", VIDIT_DIR / meta)

    rows: list[dict[str, str]] = []
    with (VIDIT_DIR / "metadata.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            # Local INCLUDE clips are already present under datasets/raw/include.
            if row.get("dataset", "").strip().upper() == "INCLUDE":
                continue
            video_path = row.get("video_path", "").strip()
            if video_path:
                rows.append(row)

    print(f"[vidit031/isl-isolated-40words] Checking {len(rows)} non-INCLUDE clips...", flush=True)
    tasks = [
        (f"{VIDIT_BASE}/{quote(row['video_path'])}", VIDIT_DIR / row["video_path"])
        for row in rows
    ]
    downloaded = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_if_missing, url, dest) for url, dest in tasks]
        for idx, future in enumerate(as_completed(futures), 1):
            _, did_download, err = future.result()
            if err:
                errors += 1
            elif did_download:
                downloaded += 1
            if idx % 200 == 0 or idx == len(tasks):
                print(f"[vidit031] {idx}/{len(tasks)} checked ({downloaded} new, {errors} errors)", flush=True)


def download_isl500(max_per_user_word: int = 4, workers: int = 8) -> None:
    ISL500_DIR.mkdir(parents=True, exist_ok=True)
    download_if_missing(f"{ISL500_BASE}/README.md", ISL500_DIR / "README.md")
    download_if_missing(f"{ISL500_BASE}/MappingFiles/PersonDependentTrain.csv", ISL500_DIR / "PersonDependentTrain.csv")
    download_if_missing(f"{ISL500_BASE}/MappingFiles/PersonDependentTest.csv", ISL500_DIR / "PersonDependentTest.csv")

    seen: set[str] = set()
    by_word_user: dict[tuple[str, str], list[str]] = defaultdict(list)
    for csv_name in ("PersonDependentTrain.csv", "PersonDependentTest.csv"):
        for line in (ISL500_DIR / csv_name).read_text(encoding="utf-8").splitlines():
            if "/" not in line:
                continue
            parts = line.strip().split("/")
            user, fname = parts[-2], parts[-1]
            if fname.startswith("_mnt_") or "__" not in fname or not fname.endswith(".h5"):
                continue
            rel = f"{user}/{fname}"
            if rel in seen:
                continue
            seen.add(rel)
            word = fname.split("__", 1)[0].replace("_", " ").strip().lower()
            by_word_user[(word, user)].append(rel)

    selected = [
        rel
        for _, rels in sorted(by_word_user.items())
        for rel in sorted(rels)[:max_per_user_word]
    ]
    print(
        f"[ISL500/ISL-DATA] Downloading up to {len(selected)} MediaPipe .h5 clips "
        f"across {len({w for w, _ in by_word_user})} words...",
        flush=True,
    )
    tasks = [
        (f"{ISL500_BASE}/Landmarks/MediaPipe/{quote(rel)}", ISL500_DIR / "MediaPipe" / rel)
        for rel in selected
    ]
    downloaded = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_if_missing, url, dest) for url, dest in tasks]
        for idx, future in enumerate(as_completed(futures), 1):
            _, did_download, err = future.result()
            if err:
                errors += 1
            elif did_download:
                downloaded += 1
            if idx % 1000 == 0 or idx == len(tasks):
                print(f"[ISL500] {idx}/{len(tasks)} checked ({downloaded} new, {errors} errors)", flush=True)


def main() -> None:
    download_vidit40()
    download_isl500()


if __name__ == "__main__":
    main()
