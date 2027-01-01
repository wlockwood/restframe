"""Download the optional AI models and put them where Restframe looks for them.

    python -m pip install onnx
    python tools/get_models.py

About 75 MB. Pass a folder to use that instead, and set RESTFRAME_MODELS_DIR to
it. Files that are already there are kept. ONNX Runtime is a separate download.

Each model has its own license. Check those before you use or share the files.
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

LIGHTGLUE = "https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v1.0.0/"
MODELS = {  # name: (address, SHA-256 of the download)
    "superpoint.onnx": (LIGHTGLUE + "superpoint.onnx", "234d12c9f523292efb34e0ca513b011050b0c052700da9c01787b9356a1138d2"),
    "lightglue_sp.onnx": (LIGHTGLUE + "superpoint_lightglue_fused_cpu.onnx", "4f44f440bc08f71afc2ba619d33154d395284001c1387b14a3b58a3224f9490e"),
    "modnet.onnx": ("https://huggingface.co/Xenova/modnet/resolve/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx", "07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9"),
}
# Restframe expects these output names.
OUTPUTS = {"matches0": "matches", "mscores0": "mscores"}


def default_folder():
    """The same folder as models_dir() in src/engine/options.rs."""
    if folder := os.environ.get("RESTFRAME_MODELS_DIR"):
        return Path(folder)
    if sys.platform == "win32":
        base = Path(os.environ["LOCALAPPDATA"])
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return base / "restframe/models"


def download(name, url):
    # Python often lacks up-to-date certificates on Windows and macOS. curl uses the system's.
    result = subprocess.run(["curl", "-fsSL", "--retry", "2", url], stdout=subprocess.PIPE)
    if result.returncode:
        sys.exit(f"{name}: the download failed. Run this again to retry.")
    return result.stdout


def rename_outputs(data):
    import onnx

    model = onnx.load_model_from_string(data)
    for output in model.graph.output:
        output.name = OUTPUTS.get(output.name, output.name)
    for node in model.graph.node:
        for names in (node.input, node.output):
            for i, name in enumerate(names):
                names[i] = OUTPUTS.get(name, name)
    for value in model.graph.value_info:
        value.name = OUTPUTS.get(value.name, value.name)
    if not set(OUTPUTS.values()) <= {output.name for output in model.graph.output}:
        sys.exit("The LightGlue model does not have the expected outputs.")
    onnx.checker.check_model(model)
    return model.SerializeToString()


def main():
    try:
        import onnx  # noqa: F401  Checked here so that nothing is downloaded in vain.
    except ImportError:
        sys.exit("This needs the onnx package. Run: python -m pip install onnx")
    if not shutil.which("curl"):
        sys.exit("This needs curl, which comes with Windows 10 and newer and macOS. On Linux, install the curl package.")
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else default_folder()
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in MODELS.items():
        target = folder / name
        if target.exists():
            print(f"{name}: already there")
            continue
        print(f"{name}: downloading", flush=True)
        data = download(name, url)
        if hashlib.sha256(data).hexdigest() != expected:
            sys.exit(f"{name}: the download is not the file that was tested, so it was not saved.")
        if name == "lightglue_sp.onnx":
            data = rename_outputs(data)
        part = target.with_suffix(".part")
        part.write_bytes(data)
        part.replace(target)
    print(f"The models are in {folder}")


if __name__ == "__main__":
    main()
