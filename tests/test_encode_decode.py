

from go_engine.custom_objects.basic_position import BasicPosition
from go_engine.sgf_processing.make_feature_planes import make_feature_planes
from go_engine.sgf_processing.encode import encode_into_binary
from go_engine.sgf_processing.decode_bits import decode_batch,batch_yielder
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

def write_fake_shards(folder,amount_shards,rows_per_shard):
    shard_paths = []
    row_number = 0
    for shard_number in range(amount_shards):
        shard = np.zeros((rows_per_shard,1541),dtype=np.uint8)
        for row_in_shard in range(rows_per_shard):
            shard[row_in_shard][1538:1540] = np.array([row_number],dtype=np.uint16).view(np.uint8)
            row_number += 1
        shard_path = folder / f"shard_{shard_number:04d}.npy"
        np.save(shard_path,shard)
        shard_paths.append(shard_path)
    return shard_paths


def test_batch_yielder_gives_every_row_once(tmp_path):
    #the next move of each fake row is its row number, so every number must come out exactly once
    shard_paths = write_fake_shards(tmp_path,3,8)
    seen_rows = []
    for planes,next_move,won in batch_yielder(shard_paths,4,67,2):
        for position_number in range(len(next_move)):
            seen_rows.append(int(next_move[position_number]))
    assert len(seen_rows) == 24
    for row_number in range(24):
        assert seen_rows.count(row_number) == 1


def test_batch_yielder_batches_are_full(tmp_path):
    shard_paths = write_fake_shards(tmp_path,3,8)
    for planes,next_move,won in batch_yielder(shard_paths,4,67,2):
        assert planes.shape == (4,36,19,19)
        assert len(next_move) == 4
