import os
import random
import numpy as np


SEED = 42


def set_seed(seed: int = SEED):
    """
    Set random seeds for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
