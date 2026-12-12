from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray



@dataclass(frozen=True,slots=True,kw_only=True)
class FeaturedPosition():
    player : NDArray[np.uint8]  #a full board of either 0 or 1 (0==black)
    my_stones : NDArray[np.uint8] #just 1 where my stones are 0 elsewhere
    enemy_stones : NDArray[np.uint8]

    my_liberties : NDArray[np.uint8] #of shape(8,19,19) its 8 planes one where ==1 other == 2 etc
    enemy_liberties : NDArray[np.uint8]

    my_eyes : NDArray[np.uint8]
    enemy_eyes : NDArray[np.uint8]

    legal_moves : NDArray[np.uint8]

    connections : NDArray[np.uint8] #where placing a stone would connect two points
    save_atari : NDArray[np.uint8] #where placing a stones would get me out of atari

    history : NDArray[np.uint8] #shape (10,19,19) last 10 moves
    ko_point : NDArray[np.uint8] #(19,19) the ko point , just one 1
    komi : NDArray[np.float16] ##(19,19) just a board full of the of the value of komi like 5.5


    #######things about the result

    next_move : np.uint16
    won : np.uint8

