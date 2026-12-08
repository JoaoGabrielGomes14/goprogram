##one position,
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

PASS = 361   #used for a pass, for "no ko" and for history wher its not available


@dataclass(slots=True,kw_only=True)
class FeaturedPosition:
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




class BasicPosition():
    def __init__(self,stones:np.ndarray,player:np.uint8):
        self.stones = stones
        self.player = player
        self.my_stones = self.find_whose_stones()
        self.enemy_stones = self.find_whose_stones()
    
    def find_whose_stones(self):
        if self.player == 1:
            self.my_stones = (self.stones == 1).astype(np.uint8)
            self.enemy_stones = (self.stones == -1).astype(np.uint8)
        elif self.player == 0:
            self.my_stones = (self.stones == -1).astype(np.uint8)
            self.enemy_stones = (self.stones == 1).astype(np.uint8)
        else:
            raise ValueError(f"player must be either o for blask or 1 for white, cant be {self.player}")

    def count_liberties(self, whose:int):
        if whose == 1:
            visited = set()
            for row in self.my_stones:
                for collumn in row:
                    if self.my_stones[row][collumn] != 1 or self.my_stones[row][collumn] in visited:
                        continue

          


test = BasicPosition(np.zeros((19,19),dtype=np.int8),player=np.uint8(1))
