###create more feature planes for the model to consume
from go_logic.goprogram import Board 
import numpy as np
from numpy.typing import NDArray
from encoding_logic.encode_position import Position
#first i probably need to make an object that inspects one singular position, lets not complicated the board further :wq
"""
@dataclass(slots=True,kw_only=True)
class Position:
    mine: NDArray[np.np.uint8]             #(19,19) where my stones
    enemy: NDArray[np.np.uint8]            #(19,19) where the enmey has stoens
    my_liberties: NDArray[np.np.uint8]     #(8,19,19) my libertoies, 8 planes, one planne fpr 2 liberrty anotehr for 3 etrc
    enemy_liberties: NDArray[np.np.uint8]  #(8,19,19) the same for the enemy
    my_eyes: NDArray[np.np.uint8]          #(19,19) empty points surrounded by my stones
    enemy_eyes: NDArray[np.np.uint8]       #(19,19) empty points surrounded by enemy stones
    legal: NDArray[np.np.uint8]            #(19,19) points where i can play
    connections: NDArray[np.np.uint8]      #(19,19) empty points that join my groups
    save_atari: NDArray[np.np.uint8]       #(19,19) moves that get one of my groups out of atari
    ladder_capture: NDArray[np.np.uint8]   #(19,19) moves that start a ladder i win
    ladder_escape: NDArray[np.np.uint8]    #(19,19) moves that run out of a ladder successfully
    last_moves: list[int]               #the last 10 moves, most recent first, PASS if there was none
    ko_point: int                       #cell i can't play because of ko, PASS if none
    move: int                           #the move that was actually played here, the label
    won: int                            #1 if the player to move won the game
    black: int                          #1 if black is to move
    """


#takes in Position that takes in cell
class MakeFeaturePlanes():
    def __init__(self,position: Position):
        self.position = position
        self.my_liberties = np.zeros((19,19),dtype = np.uint8)
        self.enemy_liberties = np.zeros((19,19),dtype=np.uint8)
        


        def make_liberty_planes(self):
        self.my_one_liberty_planes = (self.my_liberties >= 1).astype(np.uint8) #equivalent to the bare stones since each stones has at least one liberty
        self.my_two_liberty_planes = (self.my_liberties >= 2).astype(np.uint8)
        self.my_three_liberty_planes = (self.my_liberties >= 3).astype(np.uint8)
        self.my_four_liberty_planes = (self.my_liberties >= 4).astype(np.uint8)
        self.my_five_liberty_planes = (self.my_liberties >= 5).astype(np.uint8)
        self.my_six_liberty_planes = (self.my_liberties >= 6).astype(np.uint8)
        self.my_seven_liberty_planes = (self.my_liberties >= 7).astype(np.uint8)
        self.my_eight_plus_liberty_planes = (self.my_liberties >= 8).astype(np.uint8)
        
    
 
        self.enemy_one_liberty_planes = (self.enemy_liberties >= 1).astype(np.uint8)
        self.enemy_two_liberty_planes = (self.enemy_liberties >= 2).astype(np.uint8)
        self.enemy_three_liberty_planes = (self.enemy_liberties >= 3).astype(np.uint8)
        self.enemy_four_liberty_planes = (self.enemy_liberties >= 4).astype(np.uint8)
        self.enemy_five_liberty_planes = (self.enemy_liberties >= 5).astype(np.uint8)
        self.enemy_six_liberty_planes = (self.enemy_liberties >= 6).astype(np.uint8)
        self.enemy_seven_liberty_planes = (self.enemy_liberties >= 7).astype(np.uint8)
        self.enemy_eight_plus_liberty_planes = (self.enemy_liberties >= 8).astype(np.uint8)
       

        self.my_eyes = np.zeros((19,19),dtype=np.uint8)


        self.enemy_eyes = np.zeros((19,19),dtype=np.uint8)

        
        def find_eyes(self,player:int):
            
            if player == 1:
                stones = self.my_one_liberty_planes
                plane_eyes = self.my_eyes
            else:
                stones = self.enemy_one_liberty_planes
                plane_eyes = self.enemy_eyes 
            for row in stones:
                for collumn in row:
                    if stones[row][collumn] == 1:
                        continue
                    
                    upclear = False
                    downclear = False
                    leftclear = False
                    rigthclear = False
                   #try to index each one to chekc if there is stones there, if it trwos exception then its corner or edgfe , count as true 
                    try:
                        if stones[row-1][collumn] == 1:
                            upclear = True
                    except IndexError:
                        upclear = True

                    #repeat for others then chekc all
                    try:
                        if stones[row+1][collumn] == 1:
                            downclear = True
                    except IndexError:
                        downclear = True

                    try:
                        if stones[row][collumn-1] == 1:
                            leftclear = True
                    except IndexError:
                        leftclear = True

                    #repeat for others then chekc all
                    try:
                        if stones[row][collumn+1] == 1:
                            rigthclear = True
                    except IndexError:
                        rigthclear = True

                   
                    if (upclear ==1 and downclear == 1 and leftclear == 1 and rigthclear == 1):
                       plane_eyes[row][collumn] = 1

                    
                    
