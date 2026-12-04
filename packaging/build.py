"""Build the Jarvis download: a folder with Jarvis.exe and no source files, zipped.

    .venv\\Scripts\\python packaging\\build.py

Output: dist\\Jarvis-<version>-windows.zip. The copy signs in to the license server (license.enabled
is switched on), asks each person for their own AI key on first start, and keeps its data in
%LOCALAPPDATA%\\Jarvis. The speech models are shipped inside, so nothing is downloaded on first use.
Needs PyInstaller in the venv (pip install pyinstaller) and the models in data\\models (run voice mode
once, and `python -m app.main --setup-voice`).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config.settings import Settings  # noqa: E402
from app.licensing import APP_VERSION  # noqa: E402

HERE = ROOT / "packaging"
BUILD = ROOT / "build"
DIST = ROOT / "dist"
APP_DIR = DIST / "Jarvis"
ZIP = DIST / f"Jarvis-{APP_VERSION}-windows.zip"
# The shared settings are generic: the owner's own values (contacts' names in the speech vocabulary and
# corrections, profile links) live in data/settings.local.yaml, which is never bundled. So the shared speech
# vocabulary and corrections ship; profile links are dropped all the same, and the build stops if the
# settings it would ship contain a term from the local private list that the pre-commit check uses.
PERSONAL = {"integrations": ["profiles"]}
PRIVATE_TERMS = ROOT / "data" / "jarvis_secrets" / "private_terms.txt"


def private_terms_in(text: str) -> list[str]:
    """Terms from the private list found in text, matched the way the pre-commit check matches them."""
    if not PRIVATE_TERMS.is_file():
        return []
    terms = [t.strip() for t in PRIVATE_TERMS.read_text(encoding="utf-8").splitlines()
             if t.strip() and not t.startswith("#")]
    return [t for t in terms if re.search(r"(?<![A-Za-z])" + re.escape(t), text, re.I)]


def dist_settings() -> tuple[Path, Settings]:
    raw = yaml.safe_load((ROOT / "app" / "config" / "settings.yaml").read_text(encoding="utf-8"))
    for section, keys in PERSONAL.items():
        for key in keys:
            raw.get(section, {}).pop(key, None)
    raw.setdefault("license", {})["enabled"] = True
    if not raw["license"].get("server_url"):
        sys.exit("license.server_url is empty in app/config/settings.yaml")
    text = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)
    private = private_terms_in(text)
    if private:
        sys.exit(f"app/config/settings.yaml contains private terms ({', '.join(private)}); "
                 "move them to data/settings.local.yaml")
    settings = Settings.model_validate(raw)      # fail here, not on someone's first start
    path = BUILD / "config" / "settings.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Settings of the Jarvis download, made by packaging/build.py from app/config/settings.yaml.\n"
                    + text, encoding="utf-8")
    return path, settings


def models(settings: Settings) -> list[tuple[Path, str]]:
    voice = settings.voice
    whisper = ROOT / "data" / "models" / "whisper" / f"models--Systran--faster-whisper-{voice.stt_model}"
    piper = ROOT / "data" / "models" / "piper" / f"{voice.piper_voice}.onnx"
    missing = [str(p) for p in (whisper, piper, piper.with_suffix(".onnx.json")) if not p.exists()]
    if missing:
        sys.exit("Speech models missing (run voice mode once and `python -m app.main --setup-voice`):\n  "
                 + "\n  ".join(missing))
    return [(whisper, f"models/whisper/{whisper.name}"), (piper, "models/piper"),
            (piper.with_suffix(".onnx.json"), "models/piper")]


def pyinstaller(config: Path, data: list[tuple[Path, str]]) -> None:
    import piper

    espeak = Path(piper.__file__).parent / "espeak-ng-data"
    data = [*data, (config, "app/config"), (espeak, "piper/espeak-ng-data")]
    command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--console", "--name", "Jarvis",
               "--distpath", str(DIST), "--workpath", str(BUILD / "pyinstaller"), "--specpath", str(BUILD),
               "--paths", str(ROOT), "--collect-submodules", "app",
               "--collect-data", "openwakeword", "--collect-data", "faster_whisper",
               "--exclude-module", "pytest", "--exclude-module", "torch"]
    for source, target in data:
        command += ["--add-data", f"{source};{target}"]
    command.append(str(HERE / "jarvis_entry.py"))
    subprocess.run(command, check=True, cwd=ROOT)


def finish() -> None:
    for item in (HERE / "launchers").iterdir():
        shutil.copy2(item, APP_DIR / item.name)
    shutil.copy2(HERE / "READ ME FIRST.txt", APP_DIR / "READ ME FIRST.txt")
    ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(APP_DIR.rglob("*")):
            if path.is_file():
                archive.write(path, Path("Jarvis") / path.relative_to(APP_DIR))


def main() -> None:
    config, settings = dist_settings()
    data = models(settings)
    shutil.rmtree(APP_DIR, ignore_errors=True)
    pyinstaller(config, data)
    finish()
    size = sum(p.stat().st_size for p in APP_DIR.rglob("*") if p.is_file())
    print(f"\nBuilt {APP_DIR} ({size / 1e6:.0f} MB)\nDownload: {ZIP} ({ZIP.stat().st_size / 1e6:.0f} MB)")
    print(f"License server: {settings.license.server_url}")


if __name__ == "__main__":
    main()
