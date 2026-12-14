"""Shared build helpers for the pinned native extraction helpers.

Game-specific build scripts (``build_zzz_extract.py``) own their project,
pins and curation; this module keeps the common download, SDK, packaging and
verification steps.
"""

import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from urllib.request import urlopen
import xml.etree.ElementTree as ET
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "oodle": (
        "https://github.com/WorkingRobot/OodleUE/releases/download/2026-06-04-1357/clang-cl-x64-release.zip",
        "37f816a3e8f5a65a11f6defc8c28c0508287602767741ba4803c6a21a62a877b",
    ),
    # Microsoft-signed app-local VC++ runtime (vcruntime140.dll 14.42) for the prebuilt
    # Oodle and zlib-ng DLLs, taken from CPython's redistributable embeddable package.
    "vcruntime": (
        "https://www.python.org/ftp/python/3.14.2/python-3.14.2-embed-amd64.zip",
        "f05e28d161c6b15af64a7cb7f08b4a22b3a6b03eee71baee24ea557b3bdd5798",
    ),
}


def download(name, cache):
    url, digest = PINS[name]
    target = cache / (name + ".download")
    if (
        not target.is_file()
        or hashlib.sha256(target.read_bytes()).hexdigest() != digest
    ):
        with urlopen(url, timeout=60) as response:
            data = response.read(128 * 1024 * 1024 + 1)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Pinned {name} download checksum mismatch")
        target.write_bytes(data)
    return target.read_bytes()


def source(name, cache):
    data = download(name, cache)
    destination = cache / name
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for entry in archive.infolist():
            target = (destination / entry.filename.replace("\\", "/")).resolve()
            if (
                not target.is_relative_to(destination.resolve())
                or entry.external_attr >> 16 & 0o170000 == 0o120000
            ):
                raise ValueError("Unsafe source archive member")
        archive.extractall(destination)
    return next(path for path in destination.iterdir() if path.is_dir())


# Windows components every supported system provides. Anything else a helper binary
# imports must ship beside it, so the portable app never needs a runtime install.
SYSTEM_DLLS = frozenset(
    {
        "advapi32.dll",
        "bcrypt.dll",
        "crypt32.dll",
        "dbghelp.dll",
        "fontsub.dll",
        "iphlpapi.dll",
        "kernel32.dll",
        "mscoree.dll",
        "msvcrt.dll",
        "ntdll.dll",
        "ole32.dll",
        "oleaut32.dll",
        "rpcrt4.dll",
        "secur32.dll",
        "shell32.dll",
        "sspicli.dll",
        "ucrtbase.dll",
        "user32.dll",
        "version.dll",
        "winmm.dll",
        "ws2_32.dll",
    }
)


def bundle_vc_runtime(cache, output):
    """Place the pinned app-local VC++ runtime beside the helper's native DLLs."""
    with zipfile.ZipFile(io.BytesIO(download("vcruntime", cache))) as archive:
        (Path(output) / "vcruntime140.dll").write_bytes(
            archive.read("vcruntime140.dll")
        )


def pe_imports(data):
    """DLL names in a PE image's import and delay-import tables."""
    try:
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        if data[pe : pe + 4] != b"PE\0\0":
            raise ValueError("Malformed PE image")
        section_count = struct.unpack_from("<H", data, pe + 6)[0]
        optional_size = struct.unpack_from("<H", data, pe + 20)[0]
        optional = pe + 24
        magic = struct.unpack_from("<H", data, optional)[0]
        if magic == 0x10B:
            directories = optional + 96
        elif magic == 0x20B:
            directories = optional + 112
        else:
            raise ValueError("Malformed PE image")
        sections = []
        table = optional + optional_size
        for index in range(section_count):
            _, virtual_size, virtual_address, raw_size, raw_pointer = (
                struct.unpack_from("<8sIIII", data, table + 40 * index)
            )
            sections.append((virtual_address, max(virtual_size, raw_size), raw_pointer))

        def offset(rva):
            for start, span, raw_pointer in sections:
                if start <= rva < start + span:
                    return rva - start + raw_pointer
            raise ValueError("Malformed PE image")

        names = []
        for directory, stride, name_field in ((1, 20, 12), (13, 32, 4)):
            rva = struct.unpack_from("<I", data, directories + 8 * directory)[0]
            if not rva:
                continue
            position = offset(rva)
            while True:
                name_rva = struct.unpack_from("<I", data, position + name_field)[0]
                if not name_rva:
                    break
                start = offset(name_rva)
                end = data.index(b"\0", start)
                names.append(data[start:end].decode("ascii"))
                position += stride
        return names
    except (struct.error, IndexError, UnicodeDecodeError) as error:
        raise ValueError("Malformed PE image") from error


def check_native_imports(output):
    """Fail the build when a helper binary needs a DLL that is neither bundled nor Windows."""
    output = Path(output)
    # Windows resolves dependencies from the executable's directory, so only top-level files count.
    bundled = {path.name.lower() for path in output.iterdir() if path.is_file()}
    unresolved = {}
    for path in sorted(output.rglob("*")):
        if path.suffix.lower() not in (".dll", ".exe") or not path.is_file():
            continue
        missing = sorted(
            {
                name
                for name in pe_imports(path.read_bytes())
                if name.lower() not in bundled
                and name.lower() not in SYSTEM_DLLS
                and not name.lower().startswith(("api-ms-win-", "ext-ms-"))
            },
            key=str.lower,
        )
        if missing:
            unresolved[path.relative_to(output).as_posix()] = missing
    if unresolved:
        raise ValueError(
            "Helper binaries import DLLs that are neither bundled nor part of Windows: "
            + "; ".join(
                f"{file}: {', '.join(names)}" for file, names in unresolved.items()
            )
        )


def run(command, **options):
    subprocess.run([str(part) for part in command], check=True, **options)


class MissingDotnetSdk(RuntimeError):
    """A required build prerequisite is unavailable."""


def resolve_dotnet(project, requested="dotnet"):
    """Verify the SDK selected by .NET under the project's global.json policy."""
    version = json.loads((project / "global.json").read_text(encoding="utf-8"))["sdk"][
        "version"
    ]
    resolved = shutil.which(str(requested))
    if resolved:
        resolved = str(Path(resolved).resolve())
        try:
            result = subprocess.run(
                [resolved, "--version"],
                cwd=project,
                capture_output=True,
                text=True,
                timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={**os.environ, "DOTNET_CLI_TELEMETRY_OPTOUT": "1"},
            )
        except (OSError, subprocess.TimeoutExpired):
            result = None
        if (
            result is not None
            and result.returncode == 0
            and re.fullmatch(r"\d+\.\d+\.\d+", result.stdout.strip())
            and tuple(map(int, result.stdout.strip().split(".")))
            >= tuple(map(int, version.split(".")))
        ):
            selected = result.stdout.strip()
            print(f"Using .NET SDK {selected}: {resolved}", flush=True)
            return resolved
    raise MissingDotnetSdk(
        f".NET SDK {version} or a newer stable SDK allowed by global.json is required to build the native helpers. "
        "Install a compatible SDK and make dotnet available on PATH, or pass --dotnet <path-to-dotnet>. "
        "A runtime-only installation or an older SDK cannot build the helpers."
    )


def sdk_version(dotnet, project):
    """Return the SDK version .NET selects in *project* (part of the build inputs)."""
    result = subprocess.run(
        [str(dotnet), "--version"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        env={**os.environ, "DOTNET_CLI_TELEMETRY_OPTOUT": "1"},
    )
    return result.stdout.strip()


def inputs_fingerprint(project, sdk, scripts=()):
    """Digest everything that determines a helper publish.

    Covers the project's sources and dependency locks, the pinned upstream
    downloads, the build scripts and bundled notices, and the selected SDK.
    Build outputs (bin/obj) and the lock copies restore writes are excluded.
    """
    project = Path(project)
    digest = hashlib.sha256()
    digest.update(json.dumps({"sdk": sdk, "pins": PINS}, sort_keys=True).encode())
    named = [
        ("tool:" + Path(path).name, Path(path))
        for path in (Path(__file__), *scripts, ROOT / "docs/THIRD_PARTY_NOTICES.md")
    ]
    for path in sorted(project.rglob("*")):
        relative = path.relative_to(project)
        if (
            path.is_file()
            and not {"bin", "obj"} & set(relative.parts[:-1])
            and not path.name.endswith("packages.lock.json")
        ):
            named.append((relative.as_posix(), path))
    for name, path in named:
        digest.update(
            name.encode()
            + b"\0"
            + hashlib.sha256(path.read_bytes()).hexdigest().encode()
            + b"\n"
        )
    return digest.hexdigest()


def up_to_date(destination, fingerprint, verify_format=False):
    """True when *destination* holds an intact publish built from *fingerprint*."""
    destination = Path(destination)
    try:
        manifest = json.loads(
            (destination / "runtime.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return False
    if not isinstance(manifest, dict):
        return False
    files = manifest.get("files")
    if (
        manifest.get("inputs") != fingerprint
        or not isinstance(files, dict)
        or not files
        or (verify_format and manifest.get("format_verified") is not True)
    ):
        return False
    root = destination.resolve()
    for relative, expected in files.items():
        path = (destination / relative).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            return False
    return True


def dependency_notices(package_cache, output):
    """Keep upstream license texts and package metadata alongside the helper."""
    notices = output / "licenses/packages"
    inventory = []
    for package in sorted(package_cache.glob("*/*/*.nupkg")):
        with zipfile.ZipFile(package) as archive:
            spec_name = next(
                name for name in archive.namelist() if name.endswith(".nuspec")
            )
            spec = ET.fromstring(archive.read(spec_name))
            metadata = next(node for node in spec if node.tag.endswith("metadata"))
            fields = {node.tag.rsplit("}", 1)[-1]: node.text for node in metadata}
            identity = fields["id"] + "-" + fields["version"]
            directory = notices / identity
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "package.nuspec").write_bytes(archive.read(spec_name))
            for name in archive.namelist():
                leaf = Path(name).name
                if any(
                    term in leaf.lower() for term in ("license", "notice", "copying")
                ):
                    (directory / leaf).write_bytes(archive.read(name))
            inventory.append(
                {
                    key: fields.get(key)
                    for key in ("id", "version", "license", "licenseUrl", "projectUrl")
                }
            )
    (output / "licenses/packages.json").write_text(
        json.dumps(inventory, indent=2) + "\n", encoding="utf-8"
    )
