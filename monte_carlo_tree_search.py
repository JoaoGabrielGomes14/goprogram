import numpy as np
from cnn import CNN
from basic_position import BasicPosition

class Node():
    def __init__(self,prior:float):
        self.prior = prior   #the porbaality the policy head gave tot his move, this comes from the mother node of this
        self.visit_count = 0 #samount of times the simulation has went through here
        self.total_value = 0.0  #added value of every possible explore bellow and this one,
        self.children = {} #dict of possible move : nodes

    def find_total_value(self):  #W = Q/N diide amount of value by the number of visits
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count


    def has_been_explored(self): #see if hjas children
        if len(self.children) > 0:
            return True
        return False


class PlayerWithSearch():
    def __init__(self,model:CNN,amount_moves_playable:int,amount_of_simulation:int,exploration_constant:float):  #amount of sims , amount of times we go to the rooot, the otehr thing, how mych i wan
        self.model = model                                                                                      # it to exploore more differentce isntead of going deeperj
        self.model.eval()
        self.amount_moves_playable = amount_moves_playable
        self.amount_of_simulation = amount_of_simulation
        self.exploration_constant = exploration_constant

    def inference(self,position:BasicPosition):  #same method as the no search player so i can later either make them inheriet or part of an abract class
        
