##one position,
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

PASS = 361   #used for a pass, for "no ko" and for history wher its not available


@dataclass(slots=True,kw_only=True)
class Position:
    mine: NDArray[np.uint8]             #(19,19) where my stones
    enemy: NDArray[np.uint8]            #(19,19) where the enmey has stoens
    my_liberties: NDArray[np.uint8]     #(8,19,19) my libertoies, 8 planes, one planne fpr 2 liberrty anotehr for 3 etrc
    enemy_liberties: NDArray[np.uint8]  #(8,19,19) the same for the enemy
    my_eyes: NDArray[np.uint8]          #(19,19) empty points surrounded by my stones
    enemy_eyes: NDArray[np.uint8]       #(19,19) empty points surrounded by enemy stones
    legal: NDArray[np.uint8]            #(19,19) points where i can play
    connections: NDArray[np.uint8]      #(19,19) empty points that join my groups
    save_atari: NDArray[np.uint8]       #(19,19) moves that get one of my groups out of atari
    ladder_capture: NDArray[np.uint8]   #(19,19) moves that start a ladder i win
    ladder_escape: NDArray[np.uint8]    #(19,19) moves that run out of a ladder successfully
    last_moves: list[int]               #the last 10 moves, most recent first, PASS if there was none
    ko_point: int                       #cell i can't play because of ko, PASS if none
    move: int                           #the move that was actually played here, the label
    won: int                            #1 if the player to move won the game
    black: int                          #1 if black is to move