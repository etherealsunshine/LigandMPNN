import io
import shlex
import tarfile
from pathlib import Path
from typing import List
import sys
import os

import modal


REPO_ROOT = Path(__file__).parent
REMOTE_REPO_PATH = Path("/workspace/LigandMPNN")
MODEL_DIR = Path("/model_params")


def _ignore_path(path: Path) -> bool:
    """
    Skip heavy local artifacts when baking the repository into the Modal image.
    """
    try:
        rel = path.relative_to(REPO_ROOT)
    except ValueError:
        return False
    if not rel.parts:
        return False
    return rel.parts[0] in {"outputs", "model_params", ".git", "__pycache__"}


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "build-essential",
        "git",
        "wget",
        "libxml2",
        "libxml2-dev",
        "libxslt1.1",
        "libxslt1-dev",
        "libglib2.0-0",
        "libgl1",
        "libsm6",
        "libxrender1",
        "libxext6",
    )
    .pip_install("pip>=24.0", "setuptools>=70.0", "wheel>=0.43")
    .pip_install_from_requirements("requirements.txt")
    .add_local_dir(
        local_path=str(REPO_ROOT),
        remote_path=str(REMOTE_REPO_PATH),
        copy=True,
        ignore=_ignore_path,
    )
)

app = modal.App("ligandmpnn-modal", image=image)
model_volume = modal.Volume.from_name(
    "ligandmpnn-model-params", create_if_missing=True
)


def _ensure_model_params() -> None:
    import subprocess

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    sentinel = MODEL_DIR / "proteinmpnn_v_48_020.pt"
    if sentinel.exists():
        return
    subprocess.check_call(
        ["bash", "get_model_params.sh", str(MODEL_DIR)],
        cwd=REMOTE_REPO_PATH,
    )


def _ensure_model_symlink() -> None:
    repo_model_dir = REMOTE_REPO_PATH / "model_params"
    if repo_model_dir.exists():
        return
    repo_model_dir.symlink_to(MODEL_DIR)


def _ensure_repo_on_path() -> None:
    repo_path = str(REMOTE_REPO_PATH)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)


@app.function(
    gpu="A10",
    timeout=60 * 60,
    volumes={str(MODEL_DIR): model_volume},
)
def run_remote(pdb_bytes: bytes, pdb_filename: str, cli_args: List[str]) -> bytes:
    import argparse
    import tempfile

    _ensure_repo_on_path()
    import run as ligandmpnn_run

    _ensure_model_params()
    _ensure_model_symlink()
    os.chdir(REMOTE_REPO_PATH)

    parser = ligandmpnn_run.build_arg_parser()
    args = parser.parse_args(cli_args)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        pdb_path = tmpdir_path / pdb_filename
        pdb_path.write_bytes(pdb_bytes)

        out_dir = tmpdir_path / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)

        args.pdb_path = str(pdb_path)
        args.out_folder = str(out_dir)

        ligandmpnn_run.main(args)

        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            tar.add(out_dir, arcname="outputs")
        return buffer.getvalue()


@app.local_entrypoint()
def main(
    pdb_path: str = "./inputs/1BC8.pdb",
    out_dir: str = "./modal_outputs",
    model_type: str = "ligand_mpnn",
    temperature: float = 0.1,
    batch_size: int = 1,
    number_of_batches: int = 1,
    extra_args: str = "",
) -> None:
    pdb_path = str(Path(pdb_path).expanduser())
    out_dir_path = Path(out_dir).expanduser()
    out_dir_path.mkdir(parents=True, exist_ok=True)

    base_cli_args = [
        "--model_type",
        model_type,
        "--temperature",
        str(temperature),
        "--batch_size",
        str(batch_size),
        "--number_of_batches",
        str(number_of_batches),
    ]
    if extra_args:
        base_cli_args.extend(shlex.split(extra_args))

    pdb_bytes = Path(pdb_path).read_bytes()
    tar_bytes = run_remote.remote(pdb_bytes, Path(pdb_path).name, base_cli_args)

    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        tar.extractall(out_dir_path)

    print(f"Modal outputs extracted to {out_dir_path}")

