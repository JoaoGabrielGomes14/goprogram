##takes in a position and should give out an object in compressed form to make shards and then batches
## layout of the output  
# two planes of 361 bits(size of board) each corresponds to either 0 or 1 for a stone there
# one plane is my stones other is enemy stones 
#9 bits needed for the played move, add padding to make a total of 92 bytes
#should be a numpy array so it can decode and shufle fast

import numpy as np
from numpy.typing import NDArray

BITS: int = 736                                  # 92 bytes * 8 bits
MOVE_BITS: NDArray[np.int64] = np.arange(8, -1, -1)   # [8, 7, 6, 5, 4, 3, 2, 1, 0]

def encode_position(cells: NDArray[np.int8], turn: int, move: int, won: int) -> NDArray[np.uint8]:
   
    bits: NDArray[np.uint8] = np.zeros(BITS, dtype=np.uint8)
    bits[0:361]   = (cells == turn)
    bits[361:722] = (cells == -turn)
    bits[722:731] = (move >> MOVE_BITS) & 1
    bits[731]     = won
    bits[732]     = (turn == -1)
    return np.packbits(bits)