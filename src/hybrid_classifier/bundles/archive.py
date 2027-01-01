"""safe extraction of untrusted .zip and .tar* bundle archives."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat
import tarfile
import zipfile

from hybrid_classifier.bundles.manifest import BundleError

_CHUNK = 65536
_RATIO_GRACE_BYTES = 4096


class ArchiveError(BundleError):
    """archive is unsafe, malformed, or exceeds extraction limits."""


@dataclass(frozen=True)
class ArchiveLimits:
    max_entries: int = 1024
    max_total_bytes: int = 512 * 1024 * 1024
    max_entry_bytes: int = 256 * 1024 * 1024
    max_compression_ratio: float = 100.0


@dataclass(frozen=True)
class ArchiveExtractionResult:
    dest_dir: Path
    files: tuple[str, ...]
    total_bytes: int


def _check_member_name(name: str) -> str:
    if not name or "\x00" in name:
        raise ArchiveError(f"archive entry has empty or NUL name: {name!r}")
    unified = name.replace("\\", "/")
    if unified.startswith("/"):
        raise ArchiveError(f"absolute archive entry rejected: {name!r}")
    win = PureWindowsPath(name)
    if win.drive or win.is_absolute() or unified.startswith("//"):
        raise ArchiveError(f"drive-letter or UNC archive entry rejected: {name!r}")
    parts = [p for p in PurePosixPath(unified).parts if p != "."]
    if not parts:
        raise ArchiveError(f"archive entry has no path components: {name!r}")
    for part in parts:
        if part == "..":
            raise ArchiveError(f"archive entry path traversal rejected: {name!r}")
        if ":" in part:
            raise ArchiveError(f"archive entry contains colon (drive or stream): {name!r}")
    return "/".join(parts)


def _check_link_target(member_name: str, target: str) -> None:
    # links are rejected outright; report the target for diagnostics.
    raise ArchiveError(f"link archive entry rejected: {member_name!r} -> {target!r}")


class _Budget:
    def __init__(self, limits: ArchiveLimits) -> None:
        self.limits = limits
        self.entries = 0
        self.total = 0

    def count_entry(self) -> None:
        self.entries += 1
        if self.entries > self.limits.max_entries:
            raise ArchiveError(f"archive entry count exceeds max_entries={self.limits.max_entries}")

    def add_bytes(self, entry_written: int, n: int, compressed_size: int | None) -> None:
        if entry_written > self.limits.max_entry_bytes:
            raise ArchiveError(f"archive entry exceeds max_entry_bytes={self.limits.max_entry_bytes}")
        if self.total + n > self.limits.max_total_bytes:
            raise ArchiveError(f"archive exceeds max_total_bytes={self.limits.max_total_bytes}")
        self.total += n
        if (
            compressed_size is not None
            and entry_written > _RATIO_GRACE_BYTES
            and entry_written > self.limits.max_compression_ratio * max(compressed_size, 1)
        ):
            raise ArchiveError(
                f"archive entry compression ratio exceeds max_compression_ratio={self.limits.max_compression_ratio}"
            )


def _safe_destination(dest: Path, rel: str) -> Path:
    target = dest / Path(*rel.split("/"))
    dest_abs = os.path.abspath(dest)
    target_abs = os.path.abspath(target)
    if os.path.commonpath([dest_abs, target_abs]) != dest_abs:
        raise ArchiveError(f"archive entry escapes destination: {rel!r}")
    # no component on the way may be a symlink planted by an earlier entry
    current = dest
    for part in rel.split("/")[:-1]:
        current = current / part
        if current.is_symlink():
            raise ArchiveError(f"archive entry traverses a symlink: {rel!r}")
    return target


def _copy_stream(src, out_path: Path, budget: _Budget, compressed_size: int | None) -> None:
    written = 0
    with out_path.open("xb") as out:
        while True:
            chunk = src.read(_CHUNK)
            if not chunk:
                break
            written += len(chunk)
            budget.add_bytes(written, len(chunk), compressed_size)
            out.write(chunk)


def _extract_zip(archive_path: Path, dest: Path, budget: _Budget) -> list[str]:
    files: list[str] = []
    seen: set[str] = set()
    try:
        zf = zipfile.ZipFile(archive_path)
    except zipfile.BadZipFile as exc:
        raise ArchiveError(f"invalid zip archive: {exc}") from exc
    with zf:
        for info in zf.infolist():
            budget.count_entry()
            rel = _check_member_name(info.filename)
            mode = (info.external_attr >> 16) & 0xFFFF
            kind = stat.S_IFMT(mode)
            if kind == stat.S_IFLNK:
                _check_link_target(info.filename, "<symlink>")
            if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ArchiveError(f"special archive entry rejected: {info.filename!r}")
            if info.flag_bits & 0x1:
                raise ArchiveError(f"encrypted archive entry rejected: {info.filename!r}")
            if rel in seen:
                raise ArchiveError(f"duplicate archive entry rejected: {rel!r}")
            seen.add(rel)
            target = _safe_destination(dest, rel)
            if info.is_dir() or kind == stat.S_IFDIR:
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                raise ArchiveError(f"archive entry would overwrite existing path: {rel!r}")
            try:
                with zf.open(info, "r") as src:
                    _copy_stream(src, target, budget, info.compress_size)
            except zipfile.BadZipFile as exc:
                raise ArchiveError(f"corrupt zip entry {rel!r}: {exc}") from exc
            files.append(rel)
    return files


def _extract_tar(archive_path: Path, dest: Path, budget: _Budget) -> list[str]:
    files: list[str] = []
    seen: set[str] = set()
    compressed_total = archive_path.stat().st_size
    try:
        tf = tarfile.open(archive_path, mode="r:*")
    except tarfile.TarError as exc:
        raise ArchiveError(f"invalid tar archive: {exc}") from exc
    with tf:
        compressed = tf.format is not None and _is_compressed_tar(archive_path)
        start_total = budget.total
        for member in tf:
            budget.count_entry()
            rel = _check_member_name(member.name)
            if member.issym() or member.islnk():
                _check_link_target(member.name, member.linkname)
            if not (member.isfile() or member.isdir()):
                raise ArchiveError(f"special archive entry rejected: {member.name!r}")
            if member.sparse is not None:
                raise ArchiveError(f"sparse tar entry rejected: {member.name!r}")
            if rel in seen:
                raise ArchiveError(f"duplicate archive entry rejected: {rel!r}")
            seen.add(rel)
            target = _safe_destination(dest, rel)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                raise ArchiveError(f"archive entry would overwrite existing path: {rel!r}")
            src = tf.extractfile(member)
            if src is None:
                raise ArchiveError(f"tar entry has no data: {member.name!r}")
            with src:
                _copy_stream(src, target, budget, None)
            files.append(rel)
            if compressed:
                extracted = budget.total - start_total
                if (
                    extracted > _RATIO_GRACE_BYTES
                    and extracted > budget.limits.max_compression_ratio * max(compressed_total, 1)
                ):
                    raise ArchiveError(
                        "archive compression ratio exceeds "
                        f"max_compression_ratio={budget.limits.max_compression_ratio}"
                    )
    return files


def _is_compressed_tar(archive_path: Path) -> bool:
    with archive_path.open("rb") as fh:
        head = fh.read(6)
    return (
        head.startswith(b"\x1f\x8b")  # gzip
        or head.startswith(b"BZh")  # bzip2
        or head.startswith(b"\xfd7zXZ\x00")  # xz
        or head.startswith(b"\x28\xb5\x2f\xfd")  # zstd
    )


def safe_extract_archive(
    archive_path: str | Path,
    dest_dir: str | Path,
    limits: ArchiveLimits = ArchiveLimits(),
) -> ArchiveExtractionResult:
    """extract a zip or tar archive into dest_dir, rejecting unsafe entries and limit breaches.

    byte limits are enforced by counting streamed bytes, never by trusting header sizes.
    on failure, dest_dir is removed if this call created it; otherwise files written by
    this call are removed.
    """

    archive = Path(archive_path)
    dest = Path(dest_dir)
    if not archive.is_file():
        raise ArchiveError(f"archive not found: {archive}")
    if dest.is_symlink():
        raise ArchiveError(f"destination is a symlink: {dest}")
    created = not dest.exists()
    if not created and (not dest.is_dir() or any(dest.iterdir())):
        raise ArchiveError(f"destination must be a new or empty directory: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    budget = _Budget(limits)
    try:
        if zipfile.is_zipfile(archive):
            files = _extract_zip(archive, dest, budget)
        else:
            files = _extract_tar(archive, dest, budget)
    except BaseException as exc:
        if created:
            shutil.rmtree(dest, ignore_errors=True)
        else:
            for child in dest.iterdir():
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
        if isinstance(exc, (tarfile.TarError, zipfile.BadZipFile, EOFError, OSError)) and not isinstance(exc, ArchiveError):
            raise ArchiveError(f"archive extraction failed: {exc}") from exc
        raise
    return ArchiveExtractionResult(dest_dir=dest, files=tuple(files), total_bytes=budget.total)
