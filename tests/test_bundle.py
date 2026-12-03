"""S3 bundle-install tests using only small, in-memory archives."""

from dataclasses import replace
import hashlib
import io
import json
import stat
import tarfile
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from zipfile import ZipFile

import pytest

from rlbppred import assets, cli


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _tar_bytes(binary):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        member = tarfile.TarInfo("foldseek/bin/foldseek")
        member.size = len(binary)
        archive.addfile(member, io.BytesIO(binary))
    return buffer.getvalue()


def _zip_bytes(files):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    return buffer.getvalue()


class _Response(io.BytesIO):
    def __init__(self, url, data):
        super().__init__(data)
        self.url = url
        self.headers = {"Content-Length": str(len(data))}

    def geturl(self):
        return self.url


@pytest.fixture
def tiny_bundle(monkeypatch):
    binaries = {"foldseek-linux-avx2": b"tiny Linux binary", "foldseek-darwin": b"tiny macOS binary"}
    files = {
        "model.json": b'{"fixture":true}\n',
        "model.safetensors": b"tiny model file",
        "SaProt_650M_AF2.pt": b"tiny encoder",
        **{assets._BUNDLE_MEMBERS[name]: _tar_bytes(binary) for name, binary in binaries.items()},
        "LICENSE": b"fixture license",
        "MODEL_CARD.md": b"fixture model card",
        "SHA256SUMS": b"not a trust anchor",
    }
    descriptions = assets.ASSETS.copy()
    for name, member in assets._BUNDLE_MEMBERS.items():
        descriptions[name] = replace(descriptions[name], size=len(files[member]), sha256=_sha(files[member]))

    def repin(data):
        descriptions["bundle"] = replace(descriptions["bundle"], size=len(data), sha256=_sha(data))
        return data

    zip_data = repin(_zip_bytes(files))
    calls = []

    def open_response(request, timeout):
        calls.append(request.full_url)
        assert request.full_url == descriptions["bundle"].url
        return _Response(request.full_url, zip_data)

    monkeypatch.setattr(assets, "ASSETS", descriptions)
    monkeypatch.setattr(assets, "_FOLDSEEK_BINARIES",
                        {name: (len(data), _sha(data)) for name, data in binaries.items()})
    monkeypatch.setattr(assets, "build_opener", lambda handler: SimpleNamespace(open=open_response))
    return SimpleNamespace(files=files, bytes=zip_data, binaries=binaries, calls=calls, repin=repin)


def test_bundle_pin_matches_measured_s3_object():
    pin = assets.ASSETS["bundle"]
    assert pin.filename == "rlbp.zip"
    assert pin.url == "https://rlbppred.s3-accelerate.amazonaws.com/models/rlbp.zip"
    assert pin.size == 3_326_722_384
    assert pin.sha256 == "d3c13ff5c13e3715b3573653dea331c01381e6d8c7c44a3e28128735028a1e91"
    assert not pin.fallback_urls


@pytest.mark.parametrize("platform,machine,selector", [
    ("Linux", "x86_64", "foldseek-linux-avx2"), ("Darwin", "arm64", "foldseek-darwin"),
])
def test_default_setup_gets_one_zip_and_reuses_verified_install(
        tmp_path, tiny_bundle, monkeypatch, platform, machine, selector):
    monkeypatch.setattr(assets.host_platform, "system", lambda: platform)
    monkeypatch.setattr(assets.host_platform, "machine", lambda: machine)
    cache, model = tmp_path / "assets", tmp_path / "model"
    installed = assets.setup_from_bundle(cache, model)

    assert tiny_bundle.calls == [assets.ASSETS["bundle"].url]
    assert installed == {"model": model, "encoder": cache / "SaProt_650M_AF2.pt",
                         "foldseek": cache / "foldseek" / "bin" / "foldseek"}
    assert {p.name: p.read_bytes() for p in model.iterdir()} == {
        name: tiny_bundle.files[name] for name in ("model.json", "model.safetensors")
    }
    assert installed["encoder"].read_bytes() == tiny_bundle.files["SaProt_650M_AF2.pt"]
    assert installed["foldseek"].read_bytes() == tiny_bundle.binaries[selector]
    assert stat.S_IMODE(installed["foldseek"].stat().st_mode) == 0o755
    receipt = json.loads((cache / "foldseek" / "asset.json").read_text())
    assert receipt["archive_sha256"] == assets.ASSETS[selector].sha256
    assert receipt["binary_sha256"] == _sha(tiny_bundle.binaries[selector])

    # A complete verified installation does not go looking for the ZIP again.
    (cache / "rlbp.zip").unlink()
    assert assets.setup_from_bundle(cache, model) == installed
    assert tiny_bundle.calls == [assets.ASSETS["bundle"].url]
    assert not (cache / "rlbp.zip").exists()


def test_local_zip_install_is_offline_and_only_installs_requested_component(tmp_path, tiny_bundle):
    archive, cache, model = tmp_path / "local.zip", tmp_path / "cache", tmp_path / "model"
    archive.write_bytes(tiny_bundle.bytes)

    assert assets.setup_from_bundle(cache, model, components="model", archive=archive) == {"model": model}
    assert tiny_bundle.calls == []
    assert {p.name for p in model.iterdir()} == {"model.json", "model.safetensors"}
    assert not (cache / "SaProt_650M_AF2.pt").exists()
    assert not (cache / "foldseek").exists()
    assert not (cache / "rlbp.zip").exists()


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("quiet", [False, True])
def test_setup_progress_leaves_stdout_as_json(tmp_path, tiny_bundle, capsys, offline, quiet):
    cache, model = tmp_path / "assets", tmp_path / "model"
    cmd = ["setup", "--components", "model", "--assets-dir", str(cache), "--model-dir", str(model)]
    if offline:
        archive = tmp_path / "offline.zip"
        archive.write_bytes(tiny_bundle.bytes)
        cmd.extend(["--archive", str(archive)])
    if quiet:
        cmd.append("--no-progress")

    assert cli.main(cmd) == 0
    result = capsys.readouterr()
    assert json.loads(result.out) == {"model": str(model.resolve())}
    assert "\r" not in result.err
    assert urlparse(assets.ASSETS["bundle"].url).hostname not in result.err
    assert len(tiny_bundle.calls) == (0 if offline else 1)
    if quiet:
        assert not result.err
    else:
        first = "Verifying local rlbp.zip" if offline else "Downloading from S3: rlbp.zip"
        assert (result.err.index(first) < result.err.index("Checking ZIP contents")
                < result.err.index("Setup [1/1] Installing MLP"))
        assert ("Downloading" in result.err) is not offline


@pytest.mark.parametrize("quiet", [False, True])
@pytest.mark.parametrize("error_type,detail", [("http", "HTTP 503"), ("timeout", "timed out")])
def test_setup_s3_errors_do_not_expose_endpoint(tmp_path, tiny_bundle, capsys, monkeypatch, quiet, error_type, detail):
    def fail(request, timeout):
        tiny_bundle.calls.append(request.full_url)
        message = f"Could not read {request.full_url} via https://redirect.example.com/path"
        if error_type == "http":
            raise HTTPError(request.full_url, 503, message, {}, None)
        raise URLError(TimeoutError(message))

    monkeypatch.setattr(assets, "build_opener", lambda _: SimpleNamespace(open=fail))
    monkeypatch.setattr(assets.time, "sleep", lambda _: None)
    cmd = ["setup", "--components", "model", "--assets-dir", str(tmp_path / "assets"),
           "--model-dir", str(tmp_path / "model")]
    assert cli.main(cmd + (["--no-progress"] if quiet else [])) == 2
    result = capsys.readouterr()
    assert not result.out
    assert len(tiny_bundle.calls) == 3
    assert urlparse(assets.ASSETS["bundle"].url).hostname not in result.err
    assert "redirect.example.com" not in result.err
    assert "Cannot download rlbp.zip: S3:" in result.err and detail in result.err
    assert ("Retrying rlbp.zip from S3" in result.err) is not quiet


def test_no_progress_does_not_hide_errors(tmp_path, tiny_bundle, capsys):
    archive = tmp_path / "corrupt.zip"
    archive.write_bytes(b"!" + tiny_bundle.bytes[1:])
    assert cli.main(["setup", "--components", "model", "--no-progress",
                     "--archive", str(archive), "--model-dir", str(tmp_path / "model")]) == 2
    result = capsys.readouterr()
    assert not result.out
    assert result.err.startswith("rlbppred: ")
    assert "SHA-256" in result.err and len(result.err.splitlines()) == 1
    assert not tiny_bundle.calls


def test_subset_install_reuses_downloaded_zip_for_another_component(tmp_path, tiny_bundle):
    cache, model = tmp_path / "assets", tmp_path / "model"
    assert assets.setup_from_bundle(cache, model, components="model") == {"model": model}
    assert (cache / "rlbp.zip").read_bytes() == tiny_bundle.bytes
    assert assets.setup_from_bundle(cache, model, components="encoder") == {"encoder": cache / "SaProt_650M_AF2.pt"}
    assert tiny_bundle.calls == [assets.ASSETS["bundle"].url]


def test_zip_digest_checked_before_install_even_if_model_is_already_cached(tmp_path, tiny_bundle):
    cache, model = tmp_path / "assets", tmp_path / "model"
    archive = tmp_path / "offline.zip"
    archive.write_bytes(tiny_bundle.bytes)
    assets.setup_from_bundle(cache, model, components="model", archive=archive)
    archive.write_bytes(b"!" + tiny_bundle.bytes[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        assets.setup_from_bundle(cache, model, components="model", archive=archive)
    assert tiny_bundle.calls == []
    assert (model / "model.safetensors").read_bytes() == tiny_bundle.files["model.safetensors"]


@pytest.mark.parametrize("layout", ["extra", "missing", "nested"])
def test_pinned_zip_with_unexpected_layout_is_not_installed(tmp_path, tiny_bundle, layout):
    files = tiny_bundle.files.copy()
    if layout == "extra":
        files["extra.txt"] = b"not expected"
    elif layout == "missing":
        files.pop("LICENSE")
    else:
        files["nested/model.safetensors"] = files.pop("model.safetensors")
    archive = tmp_path / "offline.zip"
    archive.write_bytes(tiny_bundle.repin(_zip_bytes(files)))
    model = tmp_path / "model"

    with pytest.raises(ValueError, match="expected flat members"):
        assets.setup_from_bundle(tmp_path / "assets", model, components="model", archive=archive)
    assert not model.exists()
    assert tiny_bundle.calls == []


def test_member_digest_checked_before_model_directory_is_published(tmp_path, tiny_bundle):
    files = tiny_bundle.files.copy()
    files["model.json"] = b"x" * len(files["model.json"])
    archive = tmp_path / "offline.zip"
    archive.write_bytes(tiny_bundle.repin(_zip_bytes(files)))
    model = tmp_path / "model"

    with pytest.raises(ValueError, match=r"ZIP member model\.json.*SHA-256"):
        assets.setup_from_bundle(tmp_path / "assets", model, components="model", archive=archive)
    assert not model.exists()
    assert not list(tmp_path.glob(".rlbppred-model-*"))
    assert tiny_bundle.calls == []
