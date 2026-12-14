"""One bounded native extraction session shared by the Unity game readers."""

import json
from pathlib import Path
from stat import S_ISREG
import subprocess
import time


MAX_RESPONSE = 32 * 1024 * 1024
MAX_EXPORT_BYTES = 160 * 1024 * 1024
MAX_WORK_BYTES = 4 * 1024 ** 3


class ExtractionCancelled(ValueError):
    pass


class SearchTruncated(ValueError):
    pass


def check_cancelled(cancel):
    if cancel.is_set():
        raise ExtractionCancelled("Extraction cancelled; existing Asset files were preserved.")


def clear_samples(work):
    """Remove native sample buffers; bounded jobs must not keep accumulating them."""
    for file in Path(work).glob("samples-*.bin"):
        file.unlink(missing_ok=True)


class Client:

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait()
            if process.stdin:
                process.stdin.close()

    def _check_output_budget(self):
        total = 0
        for file in self.work.rglob("*"):
            check_cancelled(self.cancel)
            try:
                info = file.stat()
            except FileNotFoundError:
                continue  # The helper atomically renames response files while running.
            if S_ISREG(info.st_mode):
                size = info.st_size
                total += size
                if size > MAX_EXPORT_BYTES or total > MAX_WORK_BYTES:
                    raise ValueError("Native game exports exceeded the temporary output budget; existing Asset files were preserved.")

    def call(self, operation, *, timeout=600, **arguments):
        check_cancelled(self.cancel)
        self.serial += 1
        output = self.work / f"command-{self.serial}.json"
        try:
            self._check_output_budget()
            if self.process is None:
                self.process = subprocess.Popen(
                    self.command(),
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            request = json.dumps(dict(id=self.serial, op=operation, **arguments)).encode("utf-8") + b"\n"
            if len(request) > 256 * 1024:
                raise ValueError("The game extraction request is too large.")
            self.process.stdin.write(request)
            self.process.stdin.flush()
            deadline = time.monotonic() + timeout
            # Most reads answer in milliseconds; back off to the coarse interval for long exports.
            delay = .001
            while not output.is_file():
                check_cancelled(self.cancel)
                self._check_output_budget()
                if self.process.poll() is not None:
                    raise ValueError("The game extraction helper stopped unexpectedly.")
                if time.monotonic() > deadline:
                    raise ValueError("The game extraction tool timed out.")
                time.sleep(delay)
                delay = min(delay * 2, .05)
            check_cancelled(self.cancel)
            self._check_output_budget()
            if output.stat().st_size > MAX_RESPONSE:
                raise ValueError("The game extraction response is too large.")
            result = json.loads(output.read_text(encoding="utf-8-sig"))
            if not isinstance(result, dict) or result.get("error"):
                raise ValueError("Game data could not be extracted. Check that the installation is complete. A game update may require a newer Mod Viewer release with updated bundled keys or parser support.")
            return result
        except (OSError, json.JSONDecodeError) as error:
            self.close()
            raise ValueError("The game extraction helper returned an invalid response.") from error
        except BaseException:
            self.close()
            raise
        finally:
            output.unlink(missing_ok=True)

    def search(self, query, kind, under, *, recursive=True):
        if query and not query[0].isalnum():
            raise ValueError("Use a character name beginning with a letter or number.")
        result = self.call("search", query=query, type=kind, under=under, recursive=recursive)
        if result.get("truncated"):
            raise SearchTruncated("The game search is too broad. Use a more specific character name.")
        packages = [row["path"] for row in result.get("results", [])]
        if any(not isinstance(package, str) or not package.startswith("Client/Content/") for package in packages):
            raise ValueError("The game search returned unsupported package identities.")
        return packages

    def names(self, package):
        """The strings of a package's name table (bounded)."""
        names = self.call("names", path=package).get("names")
        if not isinstance(names, list) or len(names) > 65536 or any(not isinstance(name, str) or len(name) > 1024 for name in names):
            raise ValueError("The game name table is unsupported.")
        return names

    def folders(self, folder):
        result = self.call("folders", folder=folder)
        names = result.get("folders", [])
        if not isinstance(names, list) or any(not isinstance(name, str) or "/" in name or "\\" in name or name in ("", ".", "..") for name in names):
            raise ValueError("The game folder listing returned unsupported names.")
        return names

    @staticmethod
    def _files(result, destination):
        files = [Path(file).resolve() for file in result.get("rootFiles", [])]
        if not files or any(not p.is_file() or not p.is_relative_to(Path(destination).resolve()) for p in files):
            raise ValueError("The game export did not produce a contained output file.")
        return files

    def export(self, kind, package, destination, format=None):
        self._format(kind, format)
        result = self.call("export", kind=kind, path=package, outDir=str(destination))
        return self._files(result, destination)

    def batch(self, kind, packages, destination, format=None):
        self._format(kind, format)
        files = {}
        for start in range(0, len(packages), 500):
            chunk = packages[start:start + 500]
            result = self.call("batch", kind=kind, paths=chunk, outDir=str(destination))
            items = result.get("items", [])
            if len(items) != len(chunk) or {item.get("path") for item in items} != set(chunk):
                raise ValueError("The game batch returned incomplete package identities.")
            for item in items:
                if item.get("state") == "completed":
                    self._files(item, destination)
                files[item["path"]] = item
        return files

    @staticmethod
    def _format(kind, format):
        if kind not in ("json", "mesh", "anim") or format not in (None, {"mesh": "ueformat", "anim": "psa"}.get(kind)):
            raise ValueError("Unsupported game extraction format.")
