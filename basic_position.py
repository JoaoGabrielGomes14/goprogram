import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass


@dataclass(frozen=True,slots=True,kw_only=True)
class BasicPosition():
    board: NDArray
    history: np.ndarray
    next_play: np.uint16
    winner: np.int8
    player: np.int8 #-1 for black to play , that is, the pieces with -1, or 1 for white pieces 1
    ko: np.uint16 #place where player cant play this turn,
    komi: np.float16        

        
