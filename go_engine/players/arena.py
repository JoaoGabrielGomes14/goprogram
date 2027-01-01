from go_engine.players.players import PlayerNoSearch
from go_engine.sgf_processing.play_game import PlayGame
import numpy as np
from numpy.typing import NDArray
import torch
from go_engine.custom_objects.board import Board
from go_engine.players.monte_carlo_tree_search import PlayerWithSearch


class Arena():
    def __init__(self,player_one:PlayerNoSearch|PlayerWithSearch,player_two:PlayerNoSearch|PlayerWithSearch): #for now only exist with no seach, after either make them inhereti or just | 
        self.p1 = player_one
        self.p2 = player_two
        self.board = Board(handycap=[],max_moves=500,komi=5.5)


    def start_game(self,is_player_one_black:bool)->tuple[str,list[int]]:
        self.board = Board(handycap=[],max_moves=500,komi=5.5)
        game_active = True

        if is_player_one_black == True:
            while game_active == True:
                match self.board.turn:
                    case -1:
                        move = self.p1.inference(self.board)
                    case 1:
                        move = self.p2.inference(self.board)
                    case _:
                        raise ValueError(f"a board turn must be either -1 or 1 cant be {self.board.turn}")
                self.board.play_move(move)

                if self.board.is_game_over() == True:
                    game_active = False
            
            black_points , white_points = self.board.count_score()
            if black_points > white_points:
                return "Player 1" , self.board.history[10:]
            else:
                return "Player 2" , self.board.history[10:]

        else:
            while game_active == True:
                current_position = self.board.give_position() 
                match self.board.turn:
                    case -1:
                        move = self.p2.inference(self.board)
                    case 1:
                        move = self.p1.inference(self.board)
                    case _:
                        raise ValueError(f"a board turn must be either -1 or 1 cant be {self.board.turn}")
                self.board.play_move(move)

                if self.board.is_game_over() == True:
                    game_active = False
            
            black_points , white_points = self.board.count_score()
            if black_points > white_points:
                return "Player 2" , self.board.history[10:]
            else:
                return "Player 1" , self.board.history[10:]

                
                
