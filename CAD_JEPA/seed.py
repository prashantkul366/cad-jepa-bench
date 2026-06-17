"""
Reproducibility utilities for CAD-JEPA.
Call set_seed(SEED) at the top of every training script.
"""
import os
import random
import numpy as np
import torch


GLOBAL_SEED = 42


def set_seed(seed: int = GLOBAL_SEED, deterministic: bool = True) -> None:
    """
    Set all random seeds for full reproducibility.

    Args:
        seed: integer seed value
        deterministic: if True, forces CUDA deterministic algorithms
                       (slight speed cost, required for exact reproducibility)
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # multi-GPU

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
        # PyTorch >= 1.8
        try:
            torch.use_deterministic_algorithms(True)
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        except AttributeError:
            pass


def worker_init_fn(worker_id: int) -> None:
    """
    DataLoader worker seed function.
    Pass as: DataLoader(..., worker_init_fn=worker_init_fn)
    Ensures each worker gets a different but deterministic seed.
    """
    worker_seed = GLOBAL_SEED + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def get_generator(seed: int = GLOBAL_SEED) -> torch.Generator:
    """
    Returns a seeded torch.Generator for DataLoader.
    Pass as: DataLoader(..., generator=get_generator())
    """
    g = torch.Generator()
    g.manual_seed(seed)
    return g