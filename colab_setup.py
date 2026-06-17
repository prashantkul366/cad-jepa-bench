"""
Standard Colab session bootstrap.
Paste into first cell of any training notebook.

Usage:
    from colab_setup import setup
    repo, data_dir, ckpt_dir = setup()
"""
import os
import subprocess
import sys


REPO_URL  = "https://github.com/prashantkul366/cad-jepa-bench.git"
REPO_DIR  = "/content/cad-jepa-bench"
DATA_DIR  = "/content/drive/MyDrive/cad-jepa-data"
CKPT_DIR  = "/content/drive/MyDrive/cad-jepa-checkpoints"
LOG_DIR   = "/content/drive/MyDrive/cad-jepa-logs"


def setup(branch: str = "main") -> tuple:
    # 1. Mount Drive
    from google.colab import drive
    drive.mount("/content/drive")

    # 2. Clone or pull repo
    if not os.path.exists(REPO_DIR):
        print(f"Cloning {REPO_URL} [{branch}]...")
        subprocess.run(
            ["git", "clone", "-b", branch, REPO_URL, REPO_DIR],
            check=True
        )
    else:
        print(f"Pulling latest [{branch}]...")
        subprocess.run(
            ["git", "-C", REPO_DIR, "pull", "origin", branch],
            check=True
        )

    # Show current commit
    result = subprocess.run(
        ["git", "-C", REPO_DIR, "log", "--oneline", "-1"],
        capture_output=True, text=True
    )
    print(f"Commit: {result.stdout.strip()}")

    # 3. Install dependencies
    subprocess.run([
        "pip", "install", "-q",
        "rotary_embedding_torch", "transformers",
        "h5py", "loguru", "rich", "einops", "tqdm"
    ], check=True)

    # 4. Sys path
    for p in [REPO_DIR,
              f"{REPO_DIR}/CadSeqProc",
              f"{REPO_DIR}/Cad_VLM"]:
        if p not in sys.path:
            sys.path.insert(0, p)

    # 5. Create Drive dirs
    for d in [DATA_DIR, CKPT_DIR, LOG_DIR]:
        os.makedirs(d, exist_ok=True)

    print(f"\n✅ Ready")
    print(f"   Branch : {branch}")
    print(f"   Data   : {DATA_DIR}")
    print(f"   Ckpts  : {CKPT_DIR}")
    print(f"   Logs   : {LOG_DIR}")

    return REPO_DIR, DATA_DIR, CKPT_DIR, LOG_DIR