from go_engine.sgf_processing.play_game import PlayGame
from go_engine.custom_objects.game_in_sgf_structure import SGFGame
import numpy as np


def make_game(handycap,moves,winner=1,komi=5):
    handycap_points = []
    for point in handycap:
        handycap_points.append(np.uint16(point))
    move_points = []
    for point in moves:
        move_points.append(np.uint16(point))
    settings = SGFGame(
            winner=np.uint8(winner),
            komi=np.float16(komi),
            handycap=handycap_points,
            moves=move_points
            )
    return PlayGame(settings)


def test_handycap_stones_are_on_the_board():
    game = make_game(handycap=[60,300],moves=[0])
    assert game.board[3][3] == -1
    assert game.board[15][15] == -1
    assert game.turn == 1


def test_no_handycap_starts_empty_with_black():
    game = make_game(handycap=[],moves=[0])
    assert np.count_nonzero(game.board) == 0
    assert game.turn == -1


def test_turn_switches_after_each_move():
    game = make_game(handycap=[],moves=[0,1])
    game.play_move()
    assert game.board[0][0] == -1
    assert game.turn == 1
    game.play_move()
    assert game.board[0][1] == 1
    assert game.turn == -1


def test_single_stone_capture():
    game = make_game(handycap=[],moves=[0,1,360,19])
    for move_number in range(4):
        game.play_move()
    assert game.board[0][0] == 0
    assert game.board[0][1] == 1
    assert game.board[1][0] == 1


def test_group_capture():
    game = make_game(handycap=[],moves=[0,2,1,19,360,20])
    for move_number in range(6):
        game.play_move()
    assert game.board[0][0] == 0
    assert game.board[0][1] == 0


def test_pass_changes_turn_but_not_board():
    game = make_game(handycap=[],moves=[361,0])
    game.play_move()
    assert np.count_nonzero(game.board) == 0
    assert game.turn == 1
    game.play_move()
    assert game.board[0][0] == 1


def test_history_keeps_the_moves():
    game = make_game(handycap=[],moves=[0,1,2])
    for move_number in range(3):
        game.play_move()
    assert game.history[-3:] == [0,1,2]
    assert len(game.give_position().history) == 10


def test_no_result_black_wins_by_counting():
    game = make_game(handycap=[],moves=[180,361],winner=2,komi=0)
    assert game.winner == 0
    assert game.current_move_index == 0 
    assert np.count_nonzero(game.board) == 0


def test_no_result_white_wins_by_counting():
    game = make_game(handycap=[],moves=[361,180],winner=2,komi=5)
    assert game.winner == 1


def test_ko_point():
    game = make_game(handycap=[],moves=[1,0,360,20,359,38,19,100])
    for move_number in range(7):
        game.play_move()
    assert game.board[0][0] == 0
    assert game.ko_point == 0
    game.play_move()
    assert game.ko_point == 361
