"""Explicit, hash-pinned downloads for the frozen inference release.

Downloads never happen during prediction without an explicit setup request.
Only authenticated files are published; corrupt caches and symlinks are refused
rather than overwritten. Large files are streamed, not loaded into memory.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import ctypes
import errno
import hashlib
from http.client import HTTPException, HTTPResponse, IncompleteRead
import json
import os
from pathlib import Path, PurePosixPath
import platform as host_platform
import shutil
from ssl import SSLError
import stat
import sys
import tarfile
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import BadZipFile, ZipFile

from . import __version__
from .encoder import CHECKPOINT_BYTES, CHECKPOINT_REVISION, CHECKPOINT_SHA256
from .progress import Progress


@dataclass(frozen=True)
class Asset:
    filename: str
    url: str
    size: int
    sha256: str
    fallback_urls: tuple[str, ...] = ()


_RELEASE = "https://github.com/callmest/RLBPPred/releases/download/v0.2.0"
_SCIDB = "https://china.scidb.cn/download?fileId="
ASSETS = {
    "bundle": Asset(
        "rlbp.zip", "https://rlbppred.s3-accelerate.amazonaws.com/models/rlbp.zip", 3_326_722_384,
        "d3c13ff5c13e3715b3573653dea331c01381e6d8c7c44a3e28128735028a1e91",
    ),
    "saprot": Asset(
        "SaProt_650M_AF2.pt",
        "https://huggingface.co/westlake-repl/SaProt_650M_AF2/resolve/"
        f"{CHECKPOINT_REVISION}/SaProt_650M_AF2.pt",
        CHECKPOINT_BYTES, CHECKPOINT_SHA256,
    ),
    "mlp-weights": Asset(
        "model.safetensors", f"{_SCIDB}1374c30fe92c9c9ce5952f68522f795e", 949_122_160,
        "e9f2db20805d6212606851a29e69b8d286ba443b8ae0e2f22872060e963ac3b5",
        (f"{_RELEASE}/model.safetensors",),
    ),
    "mlp-manifest": Asset(
        "model.json", f"{_SCIDB}ca4bd0fa92f2c0bfbc06923f8cdca96d", 1012,
        "82458d98d41b694861c24911a8554564e59a49adf471eb034a44d8da94d9c247",
        (f"{_RELEASE}/model.json",),
    ),
    "foldseek-darwin": Asset(
        "foldseek-osx-universal-10-941cd33.tar.gz",
        "https://github.com/steineggerlab/foldseek/releases/download/10-941cd33/foldseek-osx-universal.tar.gz",
        17_021_264, "6d8b07e188d443044f0c98db30aa3d4cca6750e97b50679372b54b45a664cae5",
    ),
    "foldseek-linux-avx2": Asset(
        "foldseek-linux-avx2-10-941cd33.tar.gz",
        "https://github.com/steineggerlab/foldseek/releases/download/10-941cd33/foldseek-linux-avx2.tar.gz",
        11_941_946, "e6a3e3860e76b0b7b858736f627fe680d4d7f0fc7298301d8a92b9f711d74ac7",
    ),
}
_FOLDSEEK_BINARIES = {
    "foldseek-darwin": (41_955_896, "1b446bbece6b01cf0a50b28419f353522204f44a10a5872462f8ad400d9aadab"),
    "foldseek-linux-avx2": (29_402_960, "4db94a7825d409e416643772860ddf7cfe328d582679b47e6dffda7df4d41ea0"),
}
_BUNDLE_MEMBERS = {
    "saprot": "SaProt_650M_AF2.pt",
    "mlp-weights": "model.safetensors",
    "mlp-manifest": "model.json",
    "foldseek-darwin": "foldseek-osx-universal.tar.gz",
    "foldseek-linux-avx2": "foldseek-linux-avx2.tar.gz",
}
_BUNDLE_DOCUMENTS = {"LICENSE", "MODEL_CARD.md", "SHA256SUMS"}


def _https(url):
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Model assets may only be downloaded over HTTPS without URL credentials")


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        _https(newurl)
        return super().redirect_request(request, fp, code, message, headers, newurl)


def _directory(path):
    requested = Path(path).expanduser()
    if requested.is_symlink():
        raise ValueError(f"Cache directory must not be a symbolic link: {requested}")
    requested.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not requested.is_dir():
        raise ValueError(f"Expected a directory: {requested}")
    return requested.resolve()


def _ignore_progress(_count):
    pass


def _validate_file(path, asset, *, advance=_ignore_progress):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Cached {asset.filename} is not a regular, non-symlink file")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        before = os.fstat(handle.fileno())
        if before.st_size != asset.size:
            raise ValueError(f"Cached {asset.filename} has the wrong size; move it aside before retrying")
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
            advance(len(block))
        after = os.fstat(handle.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError(f"Cached {asset.filename} changed during verification")
    if digest.hexdigest() != asset.sha256:
        raise ValueError(f"Cached {asset.filename} has the wrong SHA-256; move it aside before retrying")
    return path


def _publish_file(temporary, destination):
    # Hard-link publication is atomic and refuses even a concurrently created
    # destination. Both files live in the same directory/filesystem.
    os.link(temporary, destination)


class _TransportFailure(RuntimeError):
    def __init__(self, error, *, retryable):
        super().__init__(str(error))
        self.error = error
        self.retryable = retryable


def _s3_transport_detail(error):
    # Transport exceptions may contain the bucket hostname or a redirected URL.
    # Keep the failure actionable without reflecting untrusted exception text.
    if isinstance(error, HTTPError):
        return f"HTTP {error.code}"
    if isinstance(error, URLError):
        error = error.reason
    if isinstance(error, TimeoutError):
        return "connection or read timed out"
    if isinstance(error, IncompleteRead):
        return "connection closed before the download finished"
    if isinstance(error, SSLError):
        return "TLS connection failed"
    return "network request failed"


def _network_call(method, *args, **kwargs):
    """Separate network failures from local file or publication failures."""
    try:
        return method(*args, **kwargs)
    except HTTPError as exc:
        exc.close()
        raise _TransportFailure(exc, retryable=exc.code in {408, 429, 500, 502, 503, 504}) from exc
    except (URLError, OSError, HTTPException) as exc:
        raise _TransportFailure(exc, retryable=True) from exc


def _download_attempt(opener, url, name, asset, directory, destination, *, timeout, reporter):
    request = Request(url, headers={"User-Agent": f"RLBPPred/{__version__}", "Accept-Encoding": "identity"})
    temporary = None
    try:
        label = f"Downloading from S3: {asset.filename}" if name == "bundle" else f"Downloading {asset.filename}"
        with reporter.stage(label, asset.size, transfer=True) as advance:
            with _network_call(opener.open, request, timeout=timeout) as response:
                _https(response.geturl())
                content_length = response.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        length = int(content_length)
                    except ValueError:
                        raise ValueError(f"{name}: server sent an invalid Content-Length") from None
                    if length != asset.size:
                        raise ValueError(f"{name}: server Content-Length does not match the pinned size")
                # read1 returns available HTTP data without waiting for an entire
                # block, so the bar can still advance on a slow connection.
                read = response.read1 if isinstance(response, HTTPResponse) else response.read
                digest, total = hashlib.sha256(), 0
                with tempfile.NamedTemporaryFile(mode="w+b", prefix=".asset-", dir=directory,
                                                  delete=False) as handle:
                    temporary = Path(handle.name)
                    while True:
                        block = _network_call(read, 1024 * 1024)
                        if not block:
                            break
                        total += len(block)
                        if total > asset.size:
                            raise ValueError(f"{name}: download exceeded the pinned byte size")
                        handle.write(block)
                        digest.update(block)
                        advance(len(block))
                    if total != asset.size or digest.hexdigest() != asset.sha256:
                        raise ValueError(f"{name}: downloaded size or SHA-256 mismatch; no asset was published")
                    handle.flush()
                    os.fsync(handle.fileno())
            _publish_file(temporary, destination)
        return destination
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def download_asset(name, cache_dir, *, timeout=60, retries=2, progress=True, _reporter=None):
    """Explicitly download one named pinned asset, or verify and reuse its cache.

    Recognized names are the keys of ``ASSETS``. Unknown names, partial or corrupt
    existing files, and symlinks fail; this function never silently repairs or
    overwrites an existing cache entry. Sources are tried in order, with
    ``retries`` additional attempts per source after transient network failures.
    All sources must satisfy the same byte size and SHA-256.
    """
    if name not in ASSETS:
        raise ValueError(f"Unknown asset {name!r}; choose from {', '.join(sorted(ASSETS))}")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 600:
        raise ValueError("timeout must be greater than zero and at most 600 seconds")
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 5:
        raise ValueError("retries must be an integer between zero and five")
    asset = ASSETS[name]
    reporter = _reporter if _reporter is not None else Progress(enabled=progress)
    sources = (asset.url, *asset.fallback_urls)
    for url in sources:
        _https(url)
    directory = _directory(cache_dir)
    destination = directory / asset.filename
    if destination.exists() or destination.is_symlink():
        with reporter.stage(f"Verifying cached {asset.filename}", asset.size) as advance:
            return _validate_file(destination, asset, advance=advance)
    opener = build_opener(_HTTPSRedirect())
    is_s3_bundle = name == "bundle"
    display_name = asset.filename if is_s3_bundle else name
    failures = []
    for index, url in enumerate(sources):
        source = "S3" if is_s3_bundle else urlparse(url).hostname
        if index:
            reporter.message(f"{display_name}: trying backup source {source}")
        for attempt in range(retries + 1):
            try:
                return _download_attempt(opener, url, name, asset, directory, destination,
                                         timeout=timeout, reporter=reporter)
            except _TransportFailure as exc:
                if exc.retryable and attempt < retries:
                    reporter.message(f"Retrying {display_name} from {source} after a transient download failure")
                    time.sleep(min(attempt + 1, 2))
                    continue
                failures.append((source, exc))
                break
            except ValueError as exc:
                if len(sources) == 1:
                    raise
                failures.append((source, exc))
                break
            except OSError as exc:
                # Disk errors or exclusive-publication conflicts are local;
                # downloading again from a different server cannot fix them.
                raise RuntimeError(f"Cannot download {name}: {exc}") from exc
    details = []
    for source, exc in failures:
        detail = _s3_transport_detail(exc.error) if is_s3_bundle and isinstance(exc, _TransportFailure) else str(exc)
        details.append(f"{source}: {detail}")
    cause = None if is_s3_bundle else failures[-1][1]
    raise RuntimeError(f"Cannot download {display_name}: {'; '.join(details)}") from cause


def download_saprot(cache_dir, **kwargs):
    """Return the verified fixed-revision official SaProt-AF2 checkpoint."""
    return download_asset("saprot", cache_dir, **kwargs)


def _publish_directory(source, destination):
    """Atomically rename a directory without replacing even an empty target."""
    library = ctypes.CDLL(None, use_errno=True)
    source_bytes, destination_bytes = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin" and hasattr(library, "renamex_np"):
        function = library.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        result = function(source_bytes, destination_bytes, 4)  # RENAME_EXCL
    elif sys.platform.startswith("linux") and hasattr(library, "renameat2"):
        function = library.renameat2
        function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        result = function(-100, source_bytes, -100, destination_bytes, 1)  # AT_FDCWD, RENAME_NOREPLACE
    elif os.name == "nt":
        # Windows os.rename already refuses an existing destination.
        os.rename(source, destination)
        return
    else:
        raise RuntimeError("This platform does not support atomic non-replacing model-directory publication")
    if result != 0:
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(error, os.strerror(error), str(destination))
        raise OSError(error, os.strerror(error), str(destination))


def _write_verified(reader, writer, asset, *, problem, advance=_ignore_progress):
    digest, size = hashlib.sha256(), 0
    for block in iter(lambda: reader.read(8 * 1024 * 1024), b""):
        size += len(block)
        if size > asset.size:
            raise ValueError(problem)
        writer.write(block)
        digest.update(block)
        advance(len(block))
    if size != asset.size or digest.hexdigest() != asset.sha256:
        raise ValueError(problem)
    writer.flush()
    os.fsync(writer.fileno())


def _copy_verified(source, destination, asset):
    with source.open("rb") as reader, destination.open("xb") as writer:
        _write_verified(reader, writer, asset, problem=f"{asset.filename} cache changed during copying")


def _install_model(model_dir, write_member, *, advance=_ignore_progress):
    """Install only the two verified strict-MLP release files into a new directory.

    An already complete, exact two-file directory is verified and reused. Other
    existing targets are refused. New bundles are assembled separately and then
    published atomically, without ever replacing an existing directory.
    """
    requested = Path(model_dir).expanduser()
    if requested.is_symlink():
        raise ValueError("Model directory must not be a symbolic link")
    names = ("mlp-weights", "mlp-manifest")
    expected = [ASSETS[name] for name in names]
    if requested.exists():
        if not requested.is_dir() or {path.name for path in requested.iterdir()} != {asset.filename for asset in expected}:
            raise FileExistsError("Model target exists and is not an exact two-file inference bundle")
        for asset in expected:
            _validate_file(requested / asset.filename, asset, advance=advance)
        return requested.resolve()
    requested.parent.mkdir(parents=True, exist_ok=True)
    destination = requested.resolve()
    staging = Path(tempfile.mkdtemp(prefix=".rlbppred-model-", dir=destination.parent))
    try:
        for name, asset in zip(names, expected):
            write_member(name, staging / asset.filename)
        _publish_directory(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def download_model(model_dir, *, cache_dir=None, **kwargs):
    """Install the verified two-file model using the legacy per-file downloader."""
    cache = cache_dir if cache_dir is not None else Path.home() / ".cache" / "rlbppred" / "assets"

    def write_member(name, destination):
        _copy_verified(download_asset(name, cache, **kwargs), destination, ASSETS[name])

    return _install_model(model_dir, write_member)


def _foldseek_platform(platform, machine):
    system = host_platform.system().lower() if platform is None else str(platform).lower()
    architecture = host_platform.machine().lower() if machine is None else str(machine).lower()
    if system == "darwin" and architecture in {"arm64", "x86_64"}:
        return "foldseek-darwin"
    if system == "linux" and architecture == "x86_64":
        return "foldseek-linux-avx2"
    raise ValueError("Pinned Foldseek binaries support Darwin arm64/x86_64 and Linux x86_64 (AVX2) only")


def _extract_foldseek(archive_path, output, binary_asset, *, advance=_ignore_progress):
    """Manually copy one regular member; never use tar extract/extractall."""
    with tarfile.open(archive_path, "r:gz") as archive:
        matches = []
        for member in archive:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or "\\" in member.name:
                raise ValueError("Foldseek archive contains an unsafe member path")
            if not (member.isdir() or member.isfile()):
                raise ValueError("Foldseek archive links and special-file members are not accepted")
            if str(path) == "foldseek/bin/foldseek":
                if not member.isfile():
                    raise ValueError("Foldseek binary archive member must be a regular file")
                matches.append(member)
        if len(matches) != 1 or matches[0].size != binary_asset.size:
            raise ValueError("Foldseek archive must contain one correctly sized foldseek/bin/foldseek member")
        reader = archive.extractfile(matches[0])
        if reader is None:
            raise ValueError("Foldseek binary cannot be read from its authenticated archive")
        digest, size = hashlib.sha256(), 0
        output.parent.mkdir(parents=True)
        with reader, output.open("xb") as writer:
            for block in iter(lambda: reader.read(8 * 1024 * 1024), b""):
                size += len(block)
                if size > binary_asset.size:
                    raise ValueError("Foldseek archive binary exceeded its pinned size")
                writer.write(block)
                digest.update(block)
                advance(len(block))
            writer.flush()
            os.fsync(writer.fileno())
        if size != binary_asset.size or digest.hexdigest() != binary_asset.sha256:
            raise ValueError("Foldseek archive binary SHA-256 or size mismatch")
        output.chmod(0o755)


def _install_foldseek(cache_dir, get_archive, *, platform=None, machine=None, advance=_ignore_progress):
    """Install a pinned Foldseek binary, returning cache_dir/foldseek/bin/foldseek.

    macOS arm64/x86_64 uses the universal release; Linux x86_64 uses AVX2.
    Unsupported platforms fail explicitly. Only the authenticated regular tar
    member ``foldseek/bin/foldseek`` is copied, with mode 755. Provenance records
    both the pinned archive and extracted-binary digests. No links, arbitrary
    paths, archive scripts, or install hooks are extracted or executed.
    """
    name = _foldseek_platform(platform, machine)
    archive_asset = ASSETS[name]
    binary_size, binary_hash = _FOLDSEEK_BINARIES[name]
    binary_asset = Asset("foldseek", archive_asset.url, binary_size, binary_hash)
    root = _directory(cache_dir)
    destination = root / "foldseek"
    binary = destination / "bin" / "foldseek"
    metadata = {
        "schema_version": 1,
        "tool": "foldseek",
        "version": "10-941cd33",
        "platform_asset": name,
        "archive_url": archive_asset.url,
        "archive_bytes": archive_asset.size,
        "archive_sha256": archive_asset.sha256,
        "archive_member": "foldseek/bin/foldseek",
        "binary_bytes": binary_size,
        "binary_sha256": binary_hash,
    }
    if destination.is_symlink():
        raise ValueError("Foldseek cache directory must not be a symbolic link")
    if destination.exists():
        if not destination.is_dir() or (destination / "bin").is_symlink():
            raise ValueError("Foldseek cache is not a regular installation directory")
        _validate_file(binary, binary_asset, advance=advance)
        receipt = destination / "asset.json"
        if receipt.is_symlink() or not receipt.is_file():
            raise ValueError("Foldseek cache is missing its regular provenance receipt; move it aside before retrying")
        if receipt.stat().st_size > 16_384 or json.loads(receipt.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Foldseek cache provenance does not match the pinned platform release")
        if stat.S_IMODE(binary.stat().st_mode) != 0o755:
            raise ValueError("Cached Foldseek binary must retain its executable mode 755")
        return binary
    archive_path = get_archive(name, root / "archives")
    staging = Path(tempfile.mkdtemp(prefix=".foldseek-", dir=root))
    try:
        _extract_foldseek(archive_path, staging / "bin" / "foldseek", binary_asset, advance=advance)
        with (staging / "asset.json").open("x", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _publish_directory(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return binary


def download_foldseek(cache_dir, *, platform=None, machine=None, **kwargs):
    """Install the pinned Foldseek binary using the legacy per-file downloader."""
    def get_archive(name, directory):
        return download_asset(name, directory, **kwargs)

    return _install_foldseek(cache_dir, get_archive, platform=platform, machine=machine)


def _validate_bundle_layout(bundle):
    expected = set(_BUNDLE_MEMBERS.values()) | _BUNDLE_DOCUMENTS
    infos = bundle.infolist()
    if len(infos) != len(expected) or {info.filename for info in infos} != expected:
        raise ValueError("rlbp.zip must contain exactly the expected flat members with no duplicates")
    for info in infos:
        mode = stat.S_IFMT(info.external_attr >> 16) if info.create_system == 3 else 0
        if info.is_dir() or mode not in (0, stat.S_IFREG) or info.flag_bits & 1:
            raise ValueError("rlbp.zip accepts only regular, unencrypted files")
    for name, member in _BUNDLE_MEMBERS.items():
        if bundle.getinfo(member).file_size != ASSETS[name].size:
            raise ValueError(f"rlbp.zip member {member} does not match the pinned size")


def setup_from_bundle(assets_dir, model_dir, *, components="all", archive=None, progress=True):
    """Install the selected components from one authenticated S3 ZIP or a local copy.

    Download at most one ZIP, only when a selected component needs it. Never
    extract arbitrary paths or overwrite an existing installed component.
    """
    if components not in ("all", "model", "encoder", "foldseek"):
        raise ValueError(f"Unknown setup component: {components}")
    selected = ("model", "encoder", "foldseek") if components == "all" else (components,)
    platform_asset = _foldseek_platform(None, None) if "foldseek" in selected else None
    cache = Path(assets_dir).expanduser()
    model_dir = Path(model_dir).expanduser()
    reporter = Progress(enabled=progress)
    installed = {}
    with ExitStack() as stack:
        bundle = None

        def open_bundle():
            nonlocal bundle
            if bundle is None:
                if archive is None:
                    path = download_asset("bundle", assets_dir, _reporter=reporter)
                else:
                    asset = ASSETS["bundle"]
                    with reporter.stage("Verifying local rlbp.zip", asset.size) as advance:
                        path = _validate_file(Path(archive).expanduser(), asset, advance=advance)
                try:
                    with reporter.stage("Checking ZIP contents"):
                        opened = stack.enter_context(ZipFile(path))
                        _validate_bundle_layout(opened)
                except BadZipFile as exc:
                    raise ValueError(f"Invalid ZIP archive: {path}") from exc
                bundle = opened
            return bundle

        def write_member(name, path, advance):
            member = _BUNDLE_MEMBERS[name]
            try:
                with open_bundle().open(member) as reader, path.open("xb") as writer:
                    _write_verified(reader, writer, ASSETS[name],
                                    problem=f"ZIP member {member} has the wrong size or SHA-256",
                                    advance=advance)
            except BadZipFile as exc:
                raise ValueError(f"Invalid ZIP member: {member}") from exc

        def cache_member(name, directory, advance):
            destination = _directory(directory) / ASSETS[name].filename
            if destination.exists() or destination.is_symlink():
                return _validate_file(destination, ASSETS[name], advance=advance)
            with tempfile.TemporaryDirectory(prefix=".rlbppred-zip-", dir=destination.parent) as staging:
                path = Path(staging) / destination.name
                write_member(name, path, advance)
                _publish_file(path, destination)
            return destination

        if archive is not None:
            open_bundle()
        for index, name in enumerate(selected, 1):
            prefix = f"Setup [{index}/{len(selected)}]"
            if name == "model":
                paths = (model_dir,)
                label = "MLP"
                total = sum(ASSETS[key].size for key in ("mlp-weights", "mlp-manifest"))
            elif name == "encoder":
                paths = (cache / ASSETS["saprot"].filename,)
                label = "SaProt"
                total = ASSETS["saprot"].size
            else:
                paths = (cache / "foldseek", cache / "archives" / ASSETS[platform_asset].filename)
                label = "Foldseek"
                total = _FOLDSEEK_BINARIES[platform_asset][0]
            # These are display/preparation hints only. The installers still
            # authenticate the actual files or reacquire the ZIP if needed.
            present = [path.exists() or path.is_symlink() for path in paths]
            if name == "foldseek" and not present[0]:
                total += ASSETS[platform_asset].size
            if not any(present):
                open_bundle()
            verb = "Checking installed" if present[0] else "Installing"
            with reporter.stage(f"{prefix} {verb} {label}", total) as advance:
                if name == "model":
                    installed[name] = _install_model(
                        model_dir, lambda key, path: write_member(key, path, advance), advance=advance)
                elif name == "encoder":
                    installed[name] = cache_member("saprot", assets_dir, advance)
                else:
                    installed[name] = _install_foldseek(
                        assets_dir, lambda key, directory: cache_member(key, directory, advance),
                        advance=advance)
    return installed
