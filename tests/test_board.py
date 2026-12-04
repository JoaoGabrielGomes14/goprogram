from go_logic.goprogram import Board
import numpy as np
import random

BLACK = -1
WHITE = 1

#initialization
def test_new_board_is_ok():
    board = Board()

    assert len(board.cells) == 19 * 19
    assert (board.cells == 0).all()


def test_black_moves_first():
    board = Board()
    
    assert board.turn == BLACK


def test_every_point_is_playable():
    board = Board()
    
    assert board.available_plays == list(range(19 * 19))
 
 
def test_history_holds_only_the_empty_board():
    board = Board()
    empty_position = np.zeros(19 * 19, dtype=np.int8).tobytes()
 
    assert len(board.history) == 1
    assert empty_position in board.history
 
 
def test_flags_start_off():
    board = Board()
 
    assert board.game_over is False
    assert board.last_turn_was_pass is False
 
 
def test_custom_size_and_komi():
    board = Board(size=9, komi=6.5)
 
    assert board.size == 9
    assert board.komi == 6.5
    assert len(board.cells) == 9 * 9
    assert board.available_plays == list(range(9 * 9))


#basic moves
def test_correct_placement_of_stone():
    board = Board()
    play = 44
    board.play_turn(play)

    assert board.cells[play] == BLACK


def test_turn_changes_after_play():
    board = Board()
    play = 44
    board.play_turn(play)

    assert board.turn == WHITE


def test_after_play_removed_from_available_plays():
    board = Board()
    play = 44
    board.play_turn(play)

    assert play not in board.available_plays


def test_position_added_to_history_after_move():
    board = Board()
    board.play_turn(44)
 
    assert len(board.history) == 2
    assert board.cells.tobytes() in board.history


def test_colors_alternate_over_several_moves():
    board = Board()
    moves = [60, 100, 200, 300, 0, 360]

    for move in moves:
        board.play_turn(move)
 
    for i, move in enumerate(moves):
        expected = BLACK if i % 2 == 0 else WHITE
        assert board.cells[move] == expected
 
    assert board.turn == BLACK 


def test_illegal_move_not_affect_history():
    board = Board()
    board.play_turn(50)
    history = board.history
    available_plays = board.available_plays

    board.play_turn(50)
    assert history == board.history
    assert available_plays == board.available_plays

