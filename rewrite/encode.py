from rewrite.featured_position import FeaturedPosition
from numpy.typing import NDArray
import numpy as np


from rewrite.featured_position import FeaturedPosition
from numpy.typing import NDArray
import numpy as np


def encode_into_binary(position:FeaturedPosition)->NDArray[np.uint8]:
    my_stones = position.my_stones
    enemy_stones = position.enemy_stones
    my_liberties = position.my_liberties
    enemy_liberties = position.enemy_liberties
    my_eyes = position.my_eyes
    enemy_eyes = position.enemy_eyes
    legal_moves = position.legal_moves
    connections = position.connections
    save_atari = position.save_atari
    history = position.history
    ko_point = position.ko_point

    planes_single_dimension = np.stack([my_stones,enemy_stones,my_eyes,enemy_eyes,legal_moves,connections,save_atari,ko_point])
    total_planes = np.concatenate([planes_single_dimension,my_liberties,enemy_liberties,history])

    flat_planes = total_planes.flatten()
    packed_planes = np.packbits(flat_planes)

    player_byte = np.array([position.player[0][0]],dtype=np.uint8)
    komi_bytes = np.array([position.komi[0][0]],dtype=np.float16).view(np.uint8)
    next_move_bytes = np.array([position.next_move],dtype=np.uint16).view(np.uint8)
    won_byte = np.array([position.won],dtype=np.uint8)

    row = np.concatenate([packed_planes,player_byte,komi_bytes,next_move_bytes,won_byte])
    return row
