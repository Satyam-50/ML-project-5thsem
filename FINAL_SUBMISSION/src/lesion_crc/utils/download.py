"""Resumable downloads for datasets and pretrained weights."""
import hashlib
import os
import time
from pathlib import Path
from math import ceil

import requests


def _digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_resumable(
    url: str,
    target: Path,
    *,
    expected_size: int | None = None,
    expected_md5: str | None = None,
    retries: int = 5,
) -> Path:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")

    if target.is_file():
        if expected_size is not None and target.stat().st_size != expected_size:
            raise ValueError(f"Existing file has unexpected size: {target}")
        if expected_md5 is not None and _digest(target, "md5") != expected_md5:
            raise ValueError(f"Existing file has unexpected MD5: {target}")
        return target

    if partial.is_file() and expected_size is not None:
        partial_size = partial.stat().st_size
        if partial_size > expected_size:
            raise ValueError(f"Partial download exceeds expected size: {partial}")
        if partial_size == expected_size:
            if expected_md5 is not None and _digest(partial, "md5") != expected_md5:
                raise ValueError(f"Completed partial file has unexpected MD5: {partial}")
            os.replace(partial, target)
            return target

    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
                if offset and response.status_code == 200:
                    mode = "wb"
                    offset = 0
                elif offset and response.status_code == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise ValueError(f"Invalid Content-Range while resuming {url}")
                    mode = "ab"
                else:
                    response.raise_for_status()
                    mode = "wb"

                with partial.open(mode) as stream:
                    downloaded = offset
                    next_report = downloaded + 512 * 1024 * 1024
                    for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                        if chunk:
                            stream.write(chunk)
                            downloaded += len(chunk)
                            if downloaded >= next_report:
                                total = (
                                    f"/{expected_size}"
                                    if expected_size is not None
                                    else ""
                                )
                                print(
                                    f"{target.name}: {downloaded}{total} bytes",
                                    flush=True,
                                )
                                next_report += 512 * 1024 * 1024

            if expected_size is not None and partial.stat().st_size != expected_size:
                raise IOError(
                    f"Download size mismatch for {target}: "
                    f"{partial.stat().st_size} != {expected_size} "
                    f"({ceil(partial.stat().st_size / 1024**3)} GiB downloaded)"
                )
            if expected_md5 is not None and _digest(partial, "md5") != expected_md5:
                raise ValueError(f"Downloaded file has unexpected MD5: {target}")
            os.replace(partial, target)
            return target
        except requests.RequestException:
            if attempt + 1 == retries:
                raise
            time.sleep(min(2 ** attempt, 30))
        except IOError:
            if attempt + 1 == retries:
                raise
            time.sleep(min(2 ** attempt, 30))

    raise RuntimeError(f"Download did not complete: {url}")
