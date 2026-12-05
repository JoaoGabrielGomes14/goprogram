###create more feature planes for the model to consume
from go_logic.goprogram import Board , Position
import numpy as np
from numpy.typing import NDArray

#first i probably need to make an object that inspects one singular position, lets not complicated the board further :wq

#takes in Position that takes in cell
class MakeFeaturePlanes():
    def __init__(self,position: Position):
        self.positon = position
        self.my_liberties = self.positon.my_liberties
        self.enemy_liberties = self.positon.enemy_liberties
        
        self.my_one_liberty_planes = (self.my_liberties >= 1).astype(uint8)
        self.my_two_liberty_planes = (self.my_liberties >= 2).astype(uint8)
        self.my_three_liberty_planes = (self.my_liberties >= 3).astype(uint8)
        self.my_four_liberty_planes = (self.my_liberties >= 4).astype(uint8)
        self.my_five_liberty_planes = (self.my_liberties >= 5).astype(uint8)
        self.my_six_liberty_planes = (self.my_liberties >= 6).astype(uint8)
        self.my_seven_liberty_planes = (self.my_liberties >= 7).astype(uint8)
        self.my_eight_plus_liberty_planes = (self.my_liberties >= 8).astype(uint8)
        
    
 
        self.enemy_one_liberty_planes = (self.enemy_liberties >= 1).astype(uint8)
        self.enemy_two_liberty_planes = (self.enemy_liberties >= 2).astype(uint8)
        self.enemy_three_liberty_planes = (self.enemy_liberties >= 3).astype(uint8)
        self.enemy_four_liberty_planes = (self.enemy_liberties >= 4).astype(uint8)
        self.enemy_five_liberty_planes = (self.enemy_liberties >= 5).astype(uint8)
        self.enemy_six_liberty_planes = (self.enemy_liberties >= 6).astype(uint8)
        self.enemy_seven_liberty_planes = (self.enemy_liberties >= 7).astype(uint8)
        self.enemy_eight_plus_liberty_planes = (self.enemy_liberties >= 8).astype(uint8)
        

