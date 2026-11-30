"""Network layer: resumable downloads, remote-zip reading and Kaggle access.

Why a remote zip reader? The official HaGRID per-class archives are ~40 GB
each. Zip files keep an index (the "central directory") at the end of the file,
so with HTTP Range requests we can read that index and then fetch only the
individual images we want, without downloading whole archives. Every extracted
image is CRC-checked against the archive index.
"""
from __future__ import annotations

import struct
import threading
import time
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import requests
from tqdm import tqdm

from utils import config


class DatasetDownloadError(RuntimeError):
    """Raised with a human-readable message and the official download link."""

    def __init__(self, message: str, link: str | None = None):
        self.link = link
        full = message + (f"\nOfficial download page: {link}" if link else "")
        super().__init__(full)


# --------------------------------------------------------------------------
# Plain resumable download
# --------------------------------------------------------------------------
def download_file(url: str, dest: Path, desc: str | None = None, retries: int = 4,
                  chunk: int = 1 << 20, link: str | None = None) -> Path:
    """Download ``url`` to ``dest`` (resumable). Returns immediately if ``dest`` exists."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    last: Exception | None = None
    for attempt in range(retries):
        try:
            pos = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={pos}-"} if pos else {}
            with requests.get(url, stream=True, headers=headers, timeout=30) as r:
                if r.status_code == 416:            # already complete
                    part.replace(dest)
                    return dest
                r.raise_for_status()
                if pos and r.status_code != 206:    # server ignored Range -> restart
                    pos = 0
                total = int(r.headers.get("Content-Length", 0)) + pos
                with open(part, "ab" if pos else "wb") as f, tqdm(
                        total=total or None, initial=pos, unit="B", unit_scale=True,
                        desc=desc or dest.name) as bar:
                    for block in r.iter_content(chunk):
                        f.write(block)
                        bar.update(len(block))
            part.replace(dest)
            return dest
        except (requests.RequestException, OSError) as e:
            last = e
            time.sleep(min(2 ** attempt, 10))
    raise DatasetDownloadError(f"Could not download {url}: {last}", link or url)


def ensure_hand_landmarker_model() -> Path:
    """Download MediaPipe's hand_landmarker.task once (about 7 MB). Call from the MAIN process
    before starting worker processes, otherwise workers would download into the same file at once."""
    path = config.HAND_LANDMARKER_PATH
    if path.exists() and path.stat().st_size < 1_000_000:      # truncated/corrupt earlier download
        path.unlink()
    return download_file(config.HAND_LANDMARKER_URL, path, desc="hand_landmarker.task",
                         link="https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker")


# --------------------------------------------------------------------------
# HTTP range access + minimal remote zip reader (zip64 aware)
# --------------------------------------------------------------------------
class HTTPRange:
    def __init__(self, url: str, timeout: int = 60, retries: int = 5, link: str | None = None):
        self.url, self.timeout, self.retries, self.link = url, timeout, retries, link or url
        self._local = threading.local()
        try:
            r = self._session().get(url, headers={"Range": "bytes=0-0"}, timeout=timeout, stream=True)
        except requests.RequestException as e:
            raise DatasetDownloadError(f"Cannot reach {url}: {e}", self.link)
        try:
            if r.status_code != 206:
                raise DatasetDownloadError(
                    f"The server did not honour an HTTP range request (status {r.status_code}); "
                    "remote selective download is not possible.", self.link)
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        finally:
            r.close()

    def _session(self) -> requests.Session:
        s = getattr(self._local, "s", None)
        if s is None:
            s = self._local.s = requests.Session()
        return s

    def fetch(self, start: int, end: int) -> bytes:
        """Return bytes ``start..end`` inclusive (``end`` is clipped to the file size)."""
        end = min(end, self.size - 1)
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                r = self._session().get(self.url, headers={"Range": f"bytes={start}-{end}"},
                                        timeout=self.timeout)
                if r.status_code != 206:
                    raise IOError(f"HTTP {r.status_code}")
                if len(r.content) != end - start + 1:
                    raise IOError("short read")
                return r.content
            except (requests.RequestException, IOError) as e:
                last = e
                time.sleep(min(2 ** attempt, 10))
        raise DatasetDownloadError(f"Range request failed for {self.url}: {last}", self.link)


@dataclass
class ZipEntry:
    name: str
    offset: int
    csize: int
    usize: int
    method: int
    crc: int

    def to_list(self) -> list:
        return [self.name, self.offset, self.csize, self.usize, self.method, self.crc]

    @staticmethod
    def from_list(v: list) -> "ZipEntry":
        return ZipEntry(*v)


_CD_FMT = "<4s6H3L5H2L"          # central directory header (46 bytes)
_LH_FMT = "<4s5H3L2H"            # local file header (30 bytes)
_M32 = 0xFFFFFFFF


class RemoteZip:
    def __init__(self, url: str, link: str | None = None):
        self.url = url
        self.http = HTTPRange(url, link=link)

    # -- index ------------------------------------------------------------
    def _locate_cd(self) -> tuple[int, int]:
        size = self.http.size
        tail_len = min(size, 65536 + 22 + 20)
        tail = self.http.fetch(size - tail_len, size - 1)
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise DatasetDownloadError("Not a valid zip archive (no end-of-central-directory).", self.url)
        _, _, _, _, n_total, cd_size, cd_off, _ = struct.unpack("<4s4H2LH", tail[i:i + 22])
        if cd_off == _M32 or cd_size == _M32 or n_total == 0xFFFF:
            j = tail.rfind(b"PK\x06\x07", 0, i)
            if j < 0:
                raise DatasetDownloadError("Corrupt zip64 locator.", self.url)
            _, _, eocd64_off, _ = struct.unpack("<4sLQL", tail[j:j + 20])
            rec = self.http.fetch(eocd64_off, eocd64_off + 55)
            _, _, _, _, _, _, _, _, cd_size, cd_off = struct.unpack("<4sQ2H2L4Q", rec[:56])
        return cd_off, cd_size

    def list_entries(self, keep: Callable[[str], bool] | None = None,
                     desc: str = "Reading archive index") -> list[ZipEntry]:
        """Stream the central directory, keeping only entries accepted by ``keep``."""
        cd_off, cd_size = self._locate_cd()
        end = cd_off + cd_size
        pos, buf, out = cd_off, b"", []
        bar = tqdm(total=cd_size, unit="B", unit_scale=True, desc=desc)
        step = 8 << 20
        while True:
            if pos < end:
                chunk = self.http.fetch(pos, min(pos + step, end) - 1)
                pos += len(chunk)
                bar.update(len(chunk))
                buf += chunk
            off = 0
            while off + 46 <= len(buf):
                f = struct.unpack_from(_CD_FMT, buf, off)
                if f[0] != b"PK\x01\x02":
                    bar.close()
                    raise DatasetDownloadError("Corrupt central directory.", self.url)
                method, crc, csize, usize, nlen, elen, clen, lho = f[4], f[7], f[8], f[9], f[10], f[11], f[12], f[16]
                total = 46 + nlen + elen + clen
                if off + total > len(buf):
                    break
                name = buf[off + 46:off + 46 + nlen].decode("utf-8", "replace")
                if (csize == _M32 or usize == _M32 or lho == _M32) and elen:
                    extra = buf[off + 46 + nlen:off + 46 + nlen + elen]
                    k = 0
                    while k + 4 <= len(extra):
                        hid, hsz = struct.unpack_from("<HH", extra, k)
                        if hid == 1:
                            data, j = extra[k + 4:k + 4 + hsz], 0
                            if usize == _M32:
                                usize = struct.unpack_from("<Q", data, j)[0]; j += 8
                            if csize == _M32:
                                csize = struct.unpack_from("<Q", data, j)[0]; j += 8
                            if lho == _M32:
                                lho = struct.unpack_from("<Q", data, j)[0]; j += 8
                            break
                        k += 4 + hsz
                if not name.endswith("/") and (keep is None or keep(name)):
                    out.append(ZipEntry(name, lho, csize, usize, method, crc))
                off += total
            buf = buf[off:]
            if pos >= end:
                break
        bar.close()
        return out

    # -- content ----------------------------------------------------------
    def read(self, e: ZipEntry) -> bytes:
        """Fetch, decompress and CRC-verify one archive member."""
        buf = self.http.fetch(e.offset, e.offset + 30 + 1024 + e.csize - 1)
        f = struct.unpack_from(_LH_FMT, buf, 0)
        if f[0] != b"PK\x03\x04":
            raise IOError(f"bad local header for {e.name}")
        start = 30 + f[9] + f[10]
        if start + e.csize > len(buf):
            buf = self.http.fetch(e.offset, e.offset + start + e.csize - 1)
        raw = buf[start:start + e.csize]
        if e.method == 0:
            data = raw
        elif e.method == 8:
            data = zlib.decompress(raw, -15)
        else:
            raise IOError(f"unsupported compression method {e.method} for {e.name}")
        if (zlib.crc32(data) & _M32) != e.crc:
            raise IOError(f"CRC mismatch for {e.name}")
        return data


# --------------------------------------------------------------------------
# Kaggle
# --------------------------------------------------------------------------
def download_kaggle_dataset(slug: str, dest_dir: Path, link: str) -> Path:
    """Download a Kaggle dataset zip using the Kaggle API (kaggle.json or env vars)."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / (slug.split("/")[-1] + ".zip")
    if zip_path.exists() and zipfile.is_zipfile(zip_path):
        return zip_path
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception as e:                                   # noqa: BLE001
        raise DatasetDownloadError(f"The 'kaggle' package could not be imported: {e}", link)
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as e:                                   # noqa: BLE001
        raise DatasetDownloadError(
            "Kaggle authentication failed. Create an API token on kaggle.com (Settings -> API) and "
            "either save kaggle.json to %USERPROFILE%\\.kaggle\\kaggle.json or set the KAGGLE_USERNAME "
            f"and KAGGLE_KEY environment variables. Details: {e}", link)
    try:
        api.dataset_download_files(slug, path=str(dest_dir), unzip=False, quiet=False)
    except Exception as e:                                   # noqa: BLE001
        raise DatasetDownloadError(f"Kaggle download failed: {e}", link)
    if not zip_path.exists():
        raise DatasetDownloadError("Kaggle finished but the expected archive was not found.", link)
    return zip_path


def extract_zip(zip_path: Path, dest: Path, desc: str = "Extracting") -> None:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        for m in tqdm(members, desc=desc, unit="file"):
            zf.extract(m, dest)
