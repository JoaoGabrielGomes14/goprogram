from arena import Arena
from players import PlayerNoSearch
from monte_carlo_tree_search import PlayerWithSearch
import torch
import numpy as np
from game_in_sgf_structure import SGFGame


AMOUNT_OF_GAMES = 1e10
MAX_TIME = 1e10

def play_record_one_game(arena:Arena,current_game:int = 0,current_count_for_player_one:int = 0):
    black = False if current_game % 2 == 0 else True  
    winner , history = arena.start_game(is_player_one_black=black)
    
    current_count_for_player_one += 1 if winner == "Player 1" else current_count_for_player_one = current_count_for_player_one

    current_game += 1
    player_one_won = False if winner == "Player 1" else  False
    
    return  player_one_won , current_count_for_player_one , current_game



    
