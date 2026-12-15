
from basic_position import BasicPosition
from make_feature_planes import make_feature_planes
from encode import encode_into_binary
from decode_bits import decode_batch
import numpy as np
import pytest


def make_position(next_play,player,winner,komi):
    board = np.zeros((19,19),dtype=np.int8)
    board[3][3] = -1
    board[3][4] = -1
    board[15][15] = 1
    board[0][1] = 1
    history = np.array([361,361,361,361,361,361,361,60,300,61],dtype=np.uint16)
    basic_position = BasicPosition(
            board=board,
            history=history,
            next_play=np.uint16(next_play),
            winner=np.int8(winner),
            player=np.int8(player),
            ko=np.uint16(5),
            komi=np.float16(komi)
            )
    return make_feature_planes(basic_position)


def expected_planes(featured_position):
    single_planes = np.stack([
            featured_position.my_stones,
            featured_position.enemy_stones,
            featured_position.my_eyes,
            featured_position.enemy_eyes,
            featured_position.legal_moves,
            featured_position.connections,
            featured_position.save_atari,
            featured_position.ko_point
            ])
    return np.concatenate([single_planes,featured_position.my_liberties,featured_position.enemy_liberties,featured_position.history])


def test_encoded_row_size():
    featured_position = make_position(next_play=67,player=-1,winner=0,komi=6.5)
    row = encode_into_binary(featured_position)
    assert row.shape == (1541,)
    assert row.dtype == np.uint8


def test_round_trip_planes():
    featured_position = make_position(next_play=67,player=-1,winner=0,komi=6.5)
    rows = np.stack([encode_into_binary(featured_position)])
    planes,next_move,won = decode_batch(rows)
    assert planes.shape == (1,36,19,19)
    assert np.array_equal(planes[0][0:34],expected_planes(featured_position))


def test_round_trip_numbers():
    featured_position = make_position(next_play=67,player=1,winner=1,komi=6.5)
    rows = np.stack([encode_into_binary(featured_position)])
    planes,next_move,won = decode_batch(rows)
    assert next_move[0] == 67
    assert won[0] == 1
    assert np.all(planes[0][34] == 1) 
    assert np.all(planes[0][35] == pytest.approx(0.65)) #komi divided by 10


def test_round_trip_pass():
    featured_position = make_position(next_play=361,player=-1,winner=0,komi=6.5)
    rows = np.stack([encode_into_binary(featured_position)])
    planes,next_move,won = decode_batch(rows)
    assert next_move[0] == 361


def test_round_trip_negative_komi():
    featured_position = make_position(next_play=67,player=-1,winner=0,komi=-4.5)
    rows = np.stack([encode_into_binary(featured_position)])
    planes,next_move,won = decode_batch(rows)
    assert np.all(planes[0][35] == pytest.approx(-0.45))


def test_batch_keeps_each_position():
    first_position = make_position(next_play=67,player=-1,winner=0,komi=6.5)
    second_position = make_position(next_play=300,player=1,winner=0,komi=0.5)
    rows = np.stack([encode_into_binary(first_position),encode_into_binary(second_position)])
    planes,next_move,won = decode_batch(rows)
    assert next_move[0] == 67
    assert next_move[1] == 300
    assert won[0] == 1 
    assert won[1] == 0 
    assert np.all(planes[0][34] == 0)
    assert np.all(planes[1][34] == 1)
    assert np.array_equal(planes[1][0:34],expected_planes(second_position))