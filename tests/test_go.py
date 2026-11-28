
import random

import numpy as np


from go_logic.goprogram import Board

NUMBER_OF_GAMES = 1000
komi = 7.5
for game_count in range(NUMBER_OF_GAMES):
    size = random.randint(1,22)
    board = Board(size)
    while board.game_over is False:
        move = random.randint(0,size**3)
        board.play_turn(move)
        stop = random.randint(1,120)
        if stop == 1:
            board.pass_turn()

    score = board.score()
    print(board.cells)
    print(score)

    print("Black") if score[0] > score[1] else print("white")



#make a test to try every single game in the dataset to ensure no possible mistakes

