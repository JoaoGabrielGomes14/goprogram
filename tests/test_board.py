from go_engine.custom_objects.board import Board
import numpy as np


def play_moves(board,moves):
    for move in moves:
        board.play_move(move)


def test_copy_does_not_change_the_original():
    board = Board(handycap=[],max_moves=500,komi=7.5)
    board.play_move(0)
    copied_board = board.copy()
    copied_board.play_move(1)
    assert board.board[0][1] == 0
    assert len(board.history) == 11
    assert copied_board.board[0][1] == 1
    assert len(copied_board.history) == 12


def test_capture():
    board = Board(handycap=[],max_moves=500,komi=7.5)
    play_moves(board,[0,1,360,19])
    assert board.board[0][0] == 0


def test_ko_point():
    board = Board(handycap=[],max_moves=500,komi=7.5)
    play_moves(board,[1,0,360,20,359,38,19])
    assert board.ko_point == 0


def test_new_board_is_not_over():
    board = Board(handycap=[],max_moves=500,komi=7.5)
    assert board.is_game_over() == False


def test_one_pass_does_not_end_the_game():
    board = Board(handycap=[],max_moves=500,komi=7.5)
    play_moves(board,[0,361])
    assert board.is_game_over() == False


def test_two_passes_end_the_game():
    board = Board(handycap=[],max_moves=500,komi=7.5)
    play_moves(board,[0,361,361])
    assert board.is_game_over() == True


def test_move_limit_ends_the_game():
    board = Board(handycap=[],max_moves=3,komi=7.5)
    play_moves(board,[0,1,2])
    assert board.is_game_over() == True


def test_empty_board_score_is_only_komi():
    board = Board(handycap=[],max_moves=500,komi=7.5)
    black_points,white_points = board.count_score()
    assert black_points == 0
    assert white_points == 7.5


def test_one_stone_owns_the_whole_board():
    board = Board(handycap=[],max_moves=500,komi=7.5)
    board.play_move(180)
    black_points,white_points = board.count_score()
    assert black_points == 361
    assert white_points == 7.5


def test_give_position():
    board = Board(handycap=[],max_moves=500,komi=7.5)
    board.play_move(180)
    position = board.give_position()
    assert position.player == 1
    assert position.komi == 7.5
    assert position.ko == 361
    assert position.board[9][9] == -1
