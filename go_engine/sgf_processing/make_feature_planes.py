from go_engine.custom_objects.basic_position import BasicPosition
from go_engine.custom_objects.featured_position import FeaturedPosition
import numpy as np
from numpy.typing import NDArray
from numba import njit

def make_feature_planes(basic_position:BasicPosition) ->FeaturedPosition:
    board = basic_position.board
    history = basic_position.history
    ko_point = basic_position.ko
    next_move = basic_position.next_play
    winner = basic_position.winner
    player = basic_position.player
    komi = basic_position.komi
    my_liberties = count_liberties(board,player)
    enemy_liberties = count_liberties(board,player * -1)
    my_stones = (board == player).astype(np.uint8)
    enemy_stones = (board == (player * -1)).astype(np.uint8)
    my_eyes = find_eyes(board,player)
    enemy_eyes = find_eyes(board,player * -1)

    my_connections = find_connection(board,player)
    enemy_connections = find_connection(board,player * -1)
    
    my_legal_moves = find_legal_moves(board,player,ko_point,my_liberties,enemy_liberties)

    my_save_atari = find_save_atari(board,player,my_liberties)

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
    my_liberties_stacked = np.stack([my_one_liberties,my_two_liberties,my_three_liberties,my_four_liberties,my_five_liberties,my_six_liberties,my_seven_liberties,my_eight_liberties])
    enemy_liberties_stacked = np.stack([enemy_one_liberties,enemy_two_liberties,enemy_three_liberties,enemy_four_liberties,enemy_five_liberties,enemy_six_liberties,enemy_seven_liberties,enemy_eight_liberties])
   
    komi_plane = np.full((19,19),fill_value=komi)
    ko_plane = np.zeros((19,19),dtype=np.uint8)
    
    if ko_point != 361:
        ko_row = ko_point//19
        ko_collumn = ko_point%19
        ko_plane[ko_row][ko_collumn] = np.uint8(1)
    player_plane = np.full((19,19),fill_value=(player == 1),dtype=np.uint8)
    history_planes = np.zeros((10,19,19),dtype=np.uint8)
    for move_number in range(10):
        move = history[move_number]
        if move != 361:
            history_planes[move_number][move // 19][move % 19] = 1
    if (winner == 0 and player == -1) or (winner == 1 and player == 1):
        won = np.uint8(1)
    else:
        won = np.uint8(0)
    featured_position = FeaturedPosition(
            player=player_plane,
            my_stones=my_stones,
            enemy_stones=enemy_stones,
            my_liberties=my_liberties_stacked,
            enemy_liberties=enemy_liberties_stacked,
            my_eyes=my_eyes,
            enemy_eyes=enemy_eyes,
            legal_moves=my_legal_moves,
            connections=my_connections,
            save_atari=my_save_atari,
            history=history_planes,
            ko_point=ko_plane,
            komi=komi_plane,
            next_move=next_move,
            won=won
            )
    return featured_position



ROW_CHANGES = np.array([1,-1,0,0],dtype=np.int64)
COLLUMN_CHANGES = np.array([0,0,1,-1],dtype=np.int64)

@njit(cache=True)
def count_liberties(board:NDArray,player:np.int8)->NDArray[np.uint8]:
    result = np.zeros((19,19),dtype=np.uint8)
    visited = np.zeros((19,19),dtype=np.bool_)
    stack_rows = np.zeros(361,dtype=np.int64)
    stack_collumns = np.zeros(361,dtype=np.int64)
    group_rows = np.zeros(361,dtype=np.int64)
    group_collumns = np.zeros(361,dtype=np.int64)

    for row in range(19):
        for collumn in range(19):
            if board[row][collumn] != player:
                continue
            if visited[row][collumn]:
                continue

            is_liberty = np.zeros((19,19),dtype=np.bool_)
            liberty_count = 0
            stack_size = 0
            group_size = 0

            visited[row][collumn] = True
            stack_rows[stack_size] = row
            stack_collumns[stack_size] = collumn
            stack_size += 1

            while stack_size > 0:
                stack_size -= 1
                current_row = stack_rows[stack_size]
                current_collumn = stack_collumns[stack_size]
                group_rows[group_size] = current_row
                group_collumns[group_size] = current_collumn
                group_size += 1

                for direction in range(4):
                    neighbour_row = current_row + ROW_CHANGES[direction]
                    neighbour_collumn = current_collumn + COLLUMN_CHANGES[direction]
                    if neighbour_row < 0 or neighbour_row > 18 or neighbour_collumn < 0 or neighbour_collumn > 18:
                        continue
                    if board[neighbour_row][neighbour_collumn] == 0:
                        if not is_liberty[neighbour_row][neighbour_collumn]:
                            is_liberty[neighbour_row][neighbour_collumn] = True
                            liberty_count += 1
                    elif board[neighbour_row][neighbour_collumn] == player and not visited[neighbour_row][neighbour_collumn]:
                        visited[neighbour_row][neighbour_collumn] = True
                        stack_rows[stack_size] = neighbour_row
                        stack_collumns[stack_size] = neighbour_collumn
                        stack_size += 1

            for stone_number in range(group_size):
                result[group_rows[stone_number]][group_collumns[stone_number]] = liberty_count

    return result
   

@njit(cache=True)
def find_eyes(board:NDArray,player:np.int8) -> NDArray[np.uint8]:
    stones = (board == player).astype(np.uint8)
    directions = [(1,0),(-1,0),(0,1),(0,-1)]
    result = np.zeros((19,19),dtype=np.uint8)


    for row in range(len(stones)):
        for collumn in range(len(stones[row])):
            
            stone = board[row][collumn]
            if stone != 0:
                continue
            count = 0
            for direction in directions:
                row_change,collumn_change = direction

                new_row = row + row_change
                new_collumn = collumn + collumn_change
                if new_row < 0 or new_row > 18 or new_collumn < 0 or new_collumn > 18:
                    count  +=1
                    continue
                    
                if stones[new_row][new_collumn] == 1:
                    count +=1
            if count == 4:
                result[row][collumn] = 1
    return result
                


@njit(cache=True)
def find_connection(board:NDArray,player:np.int8)->NDArray:
    my_stones = (board == player).astype(np.uint8)
    result = np.zeros((19,19),dtype=np.uint8)

    directions = [(1,0),(-1,0),(0,1),(0,-1)]
    
    for row in range(len(my_stones)):
        for collumn in range(len(my_stones[row])):
            total = 0
            stone = board[row][collumn]
            if stone != 0:
                continue

            for direction in directions:
                row_change,collumn_change = direction
                new_row = row + row_change
                new_collumn = collumn + collumn_change
               
               
                if new_row < 0 or new_row > 18 or new_collumn < 0 or new_collumn > 18:
                    continue
               
                if my_stones[new_row][new_collumn] == 1:
                    total +=1
            if total > 1:
                result[row][collumn] = 1
    return result


@njit(cache=True)
def find_legal_moves(board:NDArray,player:np.int8,ko_point:np.uint16,my_liberties:NDArray,enemy_liberties:NDArray) -> NDArray[np.uint8]:
    directions = [(1,0),(-1,0),(0,1),(0,-1)]
    result = np.zeros((19,19),dtype=np.uint8)

    for row in range(19):
        for collumn in range(19):
            if board[row][collumn] != 0:
                continue
            if row * 19 + collumn == ko_point:
                continue

            legal = False
            for row_change,collumn_change in directions:
                new_row = row + row_change
                new_collumn = collumn + collumn_change
                if new_row < 0 or new_row > 18 or new_collumn < 0 or new_collumn > 18:
                    continue

                if board[new_row][new_collumn] == 0:
                    legal = True
                elif board[new_row][new_collumn] == player and my_liberties[new_row][new_collumn] >= 2:
                    legal = True
                elif board[new_row][new_collumn] == -player and enemy_liberties[new_row][new_collumn] == 1:
                    legal = True

            if legal:
                result[row][collumn] = 1
    return result


@njit(cache=True)
def find_save_atari(board:NDArray,player:np.int8,my_liberties:NDArray) -> NDArray[np.uint8]:
    directions = [(1,0),(-1,0),(0,1),(0,-1)]
    result = np.zeros((19,19),dtype=np.uint8)

    for row in range(19):
        for collumn in range(19):
            if board[row][collumn] != 0:
                continue

            next_to_atari = False
            for row_change,collumn_change in directions:
                new_row = row + row_change
                new_collumn = collumn + collumn_change
                if new_row < 0 or new_row > 18 or new_collumn < 0 or new_collumn > 18:
                    continue
                if board[new_row][new_collumn] == player and my_liberties[new_row][new_collumn] == 1:
                    next_to_atari = True

            if not next_to_atari:
                continue

            new_board = board.copy()
            new_board[row][collumn] = player
            enemy_liberties_after = count_liberties(new_board,-player)
            for enemy_row in range(19):
                for enemy_collumn in range(19):
                    if new_board[enemy_row][enemy_collumn] == -player and enemy_liberties_after[enemy_row][enemy_collumn] == 0:
                        new_board[enemy_row][enemy_collumn] = 0

            my_liberties_after = count_liberties(new_board,player)
            if my_liberties_after[row][collumn] >= 2:
                result[row][collumn] = 1
    return result















