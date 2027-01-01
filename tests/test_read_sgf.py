from go_engine.custom_objects.game_in_sgf_structure import SGFGame
from go_engine.sgf_processing.read_sgf import read_sgf
import pytest
import numpy as np




def write_sgf(folder, text):
    path = folder / "game.sgf"
    with open(path, "w") as file:
        file.write(text)
    return path


def test_read_normal_game(tmp_path):
    path = write_sgf(tmp_path, "(;\nSZ[19]\nKM[6.5]\nRE[W+R]\n;B[pd];W[dd];B[]\n)")
    game = read_sgf(path)
    assert game is not None
    assert game.winner == 1
    assert game.komi == 6.5
    assert game.handycap == []
    assert game.moves == [72, 60, 361]


def test_read_handycap_game(tmp_path):
    path = write_sgf(tmp_path, "(;\nSZ[19]\nHA[2]\nKM[0.5]\nRE[B+3.5]\n;AB[dd];AB[pp];W[jj];B[tt]\n)")
    game = read_sgf(path)
    assert game is not None
    assert game.winner == 0
    assert game.handycap == [60, 300]
    assert game.moves == [180, 361]


def test_read_wrong_size(tmp_path):
    path = write_sgf(tmp_path, "(;\nSZ[9]\nKM[6.5]\nRE[B+R]\n;B[cc];W[gg]\n)")
    assert read_sgf(path) is None



def test_read_unknown_komi(tmp_path):
    path = write_sgf(tmp_path, "(;\nSZ[19]\nKM[?]\nRE[W+R]\n;B[pd];W[dd]\n)")
    assert read_sgf(path) is None


def test_read_result_line_too_short(tmp_path):
    path = write_sgf(tmp_path, "(;\nSZ[19]\nKM[6.5]\nRE[\n;B[pd];W[dd]\n)")
    assert read_sgf(path) is None


def test_read_handycap_with_space(tmp_path):
    path = write_sgf(tmp_path, "(;\nSZ[19]\nHA[ ]\nKM[6.5]\nRE[W+R]\n;B[pd];W[dd]\n)")
    game = read_sgf(path)
    assert game is not None


def test_read_empty_handycap_stone_is_ignored(tmp_path):
    path = write_sgf(tmp_path, "(;\nSZ[19]\nKM[6.5]\nRE[W+R]\n;AB[];B[pd];W[dd]\n)")
    game = read_sgf(path)
    assert game is not None
    assert game.handycap == []


def test_read_negative_komi(tmp_path):
    path = write_sgf(tmp_path, "(;\nSZ[19]\nKM[-4.5]\nRE[B+R]\n;B[pd];W[dd]\n)")
    game = read_sgf(path)
    assert game is not None
    assert game.komi == -4.5


def test_read_game_without_moves(tmp_path):
    path = write_sgf(tmp_path, "(;\nSZ[19]\nKM[6.5]\nRE[W+R]\n)")
    assert read_sgf(path) is None



