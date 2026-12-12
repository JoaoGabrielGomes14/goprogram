from rewrite.basic_position import BasicPosition
from rewrite.featured_position import FeaturedPosition
import numpy as np
from numpy.typing import NDArray

def make_feature_planes(basic_position:BasicPosition) ->FeaturedPosition:
    board = basic_position.board
    history = basic_position.history
    ko_point = basic_position.ko
    next_move = basic_position.next_play
    winner = basic_position.winner
    player = basic_position.player
    my_liberties = count_liberties(board,player)
    enemy_liberties = count_liberties(board,player * -1)

    

    my_one_liberties = (my_liberties == 1).astype(np.uint8)
    my_two_liberties = (my_liberties ==  2).astype(np.uint8)
    my_three_liberties = (my_liberties == 3).astype(np.uint8)
    my_four_liberties = (my_liberties >= 4).astype(np.uint8)
    my_five_liberties = (my_liberties >= 5).astype(np.uint8)
    my_six_liberties = (my_liberties >= 6).astype(np.uint8)
    my_seven_liberties = (my_liberties >= 7).astype(np.uint8)
    my_eight_liberties = (my_liberties >= 8).astype(np.uint8)




    enemy_one_liberties = (enemy_liberties == 1).astype(np.uint8)
    enemy_two_liberties = (enemy_liberties == 2).astype(np.uint8)
    enemy_three_liberties = (enemy_liberties == 3).astype(np.uint8)
    enemy_four_liberties = (enemy_liberties >= 4).astype(np.uint8)
    enemy_five_liberties = (enemy_liberties >= 5).astype(np.uint8)
    enemy_six_liberties = (enemy_liberties >= 6).astype(np.uint8)
    enemy_seven_liberties = (enemy_liberties >= 7).astype(np.uint8)
    enemy_eight_liberties = (enemy_liberties >= 8).astype(np.uint8)
    
    #each a (8,19,19) block of the liberties
    my_liberties_stacked = np.stack([my_one_liberties,my_two_liberties,my_three_liberties.my_four_liberties,my_five_liberties,my_six_liberties,my_seven_liberties,my_eight_liberties])
    enemy_liberties_stacked = np.stack([enemy_one_liberties,enemy_two_liberties,enemy_three_liberties,enemy_four_liberties,enemy_five_liberties,enemy_six_liberties,enemy_seven_liberties,enemy_eight_liberties])
    


def count_liberties(board:NDArray,player:np.int8)->NDArray[np.uint8]:
    result = np.zeros((19,19),dtype=np.uint8)
    visited = set()
    directions = [(1,0),(-1,0),(0,1),(0,-1)]

    for row in range(19):
        for collumn in range(19):
            if board[row][collumn] != player:
                continue
            if (row,collumn) in visited:
                continue

            group = set()
            liberties = set()
            to_explore = [(row,collumn)]
            group.add((row,collumn))
            while len(to_explore) > 0:
                current_row,current_collumn = to_explore.pop()
                for row_change,collumn_change in directions:
                    neighbour_row = current_row + row_change
                    neighbour_collumn = current_collumn + collumn_change
                    if neighbour_row < 0 or neighbour_row > 18 or neighbour_collumn < 0 or neighbour_collumn > 18:
                        continue
                    if board[neighbour_row][neighbour_collumn] == 0:
                        liberties.add((neighbour_row,neighbour_collumn))
                    elif board[neighbour_row][neighbour_collumn] == player and (neighbour_row,neighbour_collumn) not in group:
                        group.add((neighbour_row,neighbour_collumn))
                        to_explore.append((neighbour_row,neighbour_collumn))

            for stone_row,stone_collumn in group:
                visited.add((stone_row,stone_collumn))
                result[stone_row][stone_collumn] = len(liberties)

    return result
            
