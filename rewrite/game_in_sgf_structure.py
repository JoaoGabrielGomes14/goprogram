from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True,slots=True,kw_only=True)
class SGFGame():
    winner: np.uint8
    komi: np.float16
    handycap: list[np.uint16] 
    moves: list[np.uint16]

    def __post_init__(self):
        if self.winner != np.uint8(0) and self.winner != np.uint8(1) and self.winner != np.uint(2):
            raise ValueError(f"winner must be eitehr 0 for black, 1 for white or 2 for not said, cant be {self.winner}")

        if self.komi < 0:
            raise ValueError(f"komi must be 0 or positive cant be {self.komi}")
        
        if self.moves == []:
            raise ValueError("moves cant be empty")


        #ensure types
        if not isinstance(self.winner,np.uint8):
            raise TypeError(f"winner must be a np.uint8 can tbe a {type(self.winner)}")

        if not isinstance(self.komi,np.float16):
            raise TypeError(f"komi must be a np.float16 cant be a {type(self.komi)}")

        if not isinstance(self.handycap,list):
            raise TypeError(f"handycap must be a list of np.uin16 cant be a {type(self.handycap)}")


        if not isinstance(self.moves,list):
            raise TypeError(f"handycap must be a list of np.uin16 cant be a {type(self.moves)}")

        first_element = self.moves[0]
        if not isinstance(first_element,np.uint16):
            raise TypeError(f"each move must be a np.uint16 cant be a {type(first_element)}")
        
