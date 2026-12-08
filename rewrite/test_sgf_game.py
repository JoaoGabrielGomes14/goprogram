import pytest
from rewrite.game_in_sgf_structure import SGFGame
import numpy as np
winner = np.uint8(0)
komi = np.float16(0.5)
handycap = [np.uint16(10),np.uint16(200),np.uint16(300)]
moves = [np.uint16(14),np.uint16(320),np.uint16(135)]
def test_create_normal_game():
    game = SGFGame(winner=winner,komi=komi,handycap=handycap,moves=moves)

    assert game.winner == np.uint8(0)
    assert game.komi == np.float16(0.5)
    assert game.handycap == [np.uint16(10),np.uint16(200),np.uint16(300)]
    assert game.moves == [np.uint16(14),np.uint16(320),np.uint16(135)]


def test_create_bad_winner_value():
    winner_here = np.uint8(100)
    with pytest.raises(ValueError):
        game = SGFGame(winner=winner_here,komi=komi,handycap=handycap,moves=moves)


def test_create_bad_winner_type():
    winner_here = np.uint64(1)
    with pytest.raises(TypeError):
        game = SGFGame(winner=winner_here,komi=komi,handycap=handycap,moves=moves)


def test_create_bad_komi_value():
    komi_here = np.float16(-1)
    with pytest.raises(ValueError):
        game = SGFGame(winner=winner,komi=komi_here,handycap=handycap,moves=moves)


def test_create_bad_komi_type():
    komi_here = 0.5
    with pytest.raises(TypeError):
        game = SGFGame(winner=winner,komi=komi_here,handycap=handycap,moves=moves)


def test_create_bad_handycap_type():
    handycap_here = (np.uint16(10),np.uint16(200))
    with pytest.raises(TypeError):
        game = SGFGame(winner=winner,komi=komi,handycap=handycap_here,moves=moves)


def test_create_bad_moves_value():
    moves_here = []
    with pytest.raises(ValueError):
        game = SGFGame(winner=winner,komi=komi,handycap=handycap,moves=moves_here)


def test_create_bad_moves_type():
    moves_here = (np.uint16(14),np.uint16(320))
    with pytest.raises(TypeError):
        game = SGFGame(winner=winner,komi=komi,handycap=handycap,moves=moves_here)


def test_create_bad_move_element_type():
    moves_here = [14,320,135]
    with pytest.raises(TypeError):
        game = SGFGame(winner=winner,komi=komi,handycap=handycap,moves=moves_here)
