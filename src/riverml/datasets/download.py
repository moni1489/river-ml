"""Загрузка внешних датасетов.

GECCO Industrial Challenge (Zenodo, CC BY 4.0) — питьевая вода, размеченные события.
HydroShare aquatic sensor QC benchmark — речные датчики с размеченными аномалиями.
Список файлов берётся из Zenodo API, поэтому имена не захардкожены.
"""
from __future__ import annotations

import sys
import time
import zipfile
from pathlib import Path

import httpx

ZENODO_RECORDS: dict[str, str] = {
    "gecco2019": "4304080",
    "gecco2018": "3884398",
    "gecco2017": "3884465",
}
HYDROSHARE_ID = "61a71043bc5240bea4baf3ec18872e9d"
KEEP_EXT = (".csv", ".zip", ".rds", ".pdf")

TIMEOUT = httpx.Timeout(30.0, read=300.0)


def _stream(client: httpx.Client, url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    with client.stream("GET", url, follow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {dst.name}: {done / total:6.1%}", end="", file=sys.stderr)
    print(file=sys.stderr)
    tmp.replace(dst)


def download_zenodo(name: str, record: str, out: Path, client: httpx.Client) -> list[Path]:
    meta = client.get(f"https://zenodo.org/api/records/{record}")
    meta.raise_for_status()
    files = meta.json().get("files", [])
    if not files:
        raise RuntimeError(f"{name}: в записи {record} нет файлов")
    target = out / name
    target.mkdir(parents=True, exist_ok=True)
    got: list[Path] = []
    for f in files:
        key: str = f["key"]
        if not key.lower().endswith(KEEP_EXT):
            continue
        dst = target / key
        if dst.exists() and dst.stat().st_size == f.get("size", -1):
            print(f"  {key}: уже есть", file=sys.stderr)
        else:
            _stream(client, f["links"]["self"], dst)
        got.append(dst)
        if dst.suffix == ".zip":
            with zipfile.ZipFile(dst) as z:
                z.extractall(target / dst.stem)
    return got


def download_hydroshare(out: Path, client: httpx.Client, retries: int = 20) -> Path:
    target = out / "hydroshare_qc"
    target.mkdir(parents=True, exist_ok=True)
    dst = target / f"{HYDROSHARE_ID}.zip"
    if not dst.exists():
        url = f"https://www.hydroshare.org/hsapi/resource/{HYDROSHARE_ID}/"
        for attempt in range(retries):
            head = client.get(url, follow_redirects=True, headers={"Range": "bytes=0-0"})
            if head.status_code in (200, 206):
                break
            if head.status_code == 202:  # HydroShare собирает архив
                print(f"  HydroShare готовит архив, жду ({attempt + 1}/{retries})", file=sys.stderr)
                time.sleep(15)
                continue
            head.raise_for_status()
        else:
            raise TimeoutError("HydroShare не отдал архив; скачай вручную со страницы ресурса")
        _stream(client, url, dst)
    with zipfile.ZipFile(dst) as z:
        z.extractall(target)
    return target


def run(out: Path, only: list[str] | None = None) -> int:
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    with httpx.Client(timeout=TIMEOUT) as client:
        for name, rec in ZENODO_RECORDS.items():
            if only and name not in only:
                continue
            print(f"[{name}] zenodo {rec}", file=sys.stderr)
            try:
                for p in download_zenodo(name, rec, out, client):
                    print(f"  ok {p}", file=sys.stderr)
            except (httpx.HTTPError, RuntimeError) as e:
                failed += 1
                print(f"  FAIL {name}: {e}", file=sys.stderr)
        if not only or "hydroshare" in only:
            print("[hydroshare]", file=sys.stderr)
            try:
                print(f"  ok {download_hydroshare(out, client)}", file=sys.stderr)
            except (httpx.HTTPError, TimeoutError, zipfile.BadZipFile) as e:
                failed += 1
                print(f"  FAIL hydroshare: {e}", file=sys.stderr)
    return failed
