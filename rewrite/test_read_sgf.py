from rewrite.game_in_sgf_structure import SGFGame
from rewrite.read_sgf import read_sgf
import pytest
import numpy as np

from rewrite.read_sgf import read_sgf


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



