from go_engine.players.players import PlayerNoSearch
from go_engine.custom_objects.basic_position import BasicPosition
import numpy as np
import torch

PASS = 361


class FakeNetwork():
    def __init__(self,favourite_moves):
        self.favourite_moves = favourite_moves

    def eval(self):
        return self

    def __call__(self,planes):
        policy_logits = torch.full((1,362),-10.0,device="cuda")
        score = 10.0
        for move in self.favourite_moves:
            policy_logits[0][move] = score
            score -= 1.0
        value_logits = torch.full((1,1),0.0,device="cuda")
        return policy_logits,value_logits


def make_position(board):
    return BasicPosition(
            board=board,
            history=np.array([361,361,361,361,361,361,361,361,361,361],dtype=np.uint16),
            next_play=np.uint16(362),
            winner=np.int8(2),
            player=np.int8(-1),
            ko=np.uint16(361),
            komi=np.float16(7.5)
            )


def test_never_plays_an_illegal_move():
    #the network likes 180 the most, but there is already a stone there
    board = np.zeros((19,19),dtype=np.int8)
    board[9][9] = 1
    player = PlayerNoSearch(FakeNetwork([180,67]),1)
    move = player.inference(make_position(board))
    assert move == 67


def test_never_fills_its_own_eye():
    #the network likes the eye at (9,9) the most
    board = np.zeros((19,19),dtype=np.int8)
    board[8][9] = -1
    board[10][9] = -1
    board[9][8] = -1
    board[9][10] = -1
    player = PlayerNoSearch(FakeNetwork([180,67]),1)
    move = player.inference(make_position(board))
    assert move == 67


def test_does_not_pass_when_it_can_still_play():
    board = np.zeros((19,19),dtype=np.int8)
    player = PlayerNoSearch(FakeNetwork([PASS,67]),1)
    move = player.inference(make_position(board))
    assert move == 67


def test_passes_when_nothing_else_is_left():
    #the whole board is black except two eyes
    board = np.full((19,19),-1,dtype=np.int8)
    board[0][0] = 0
    board[10][10] = 0
    player = PlayerNoSearch(FakeNetwork([0,67]),1)
    move = player.inference(make_position(board))
    assert move == PASS
