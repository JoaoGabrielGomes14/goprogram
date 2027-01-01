from go_engine.custom_objects.basic_position import BasicPosition
from go_engine.sgf_processing.make_feature_planes import make_feature_planes,count_liberties,find_eyes,find_connection,find_legal_moves,find_save_atari
import numpy as np

BLACK = np.int8(-1)
WHITE = np.int8(1)
NO_KO = np.uint16(361)


def empty_board():
    return np.zeros((19,19),dtype=np.int8)


def make_basic_position(board,player,winner,ko,history):
    return BasicPosition(
            board=board,
            history=np.array(history,dtype=np.uint16),
            next_play=np.uint16(67),
            winner=np.int8(winner),
            player=np.int8(player),
            ko=np.uint16(ko),
            komi=np.float16(7.5)
            )


def test_liberties_lone_stone_in_the_middle():
    board = empty_board()
    board[9][9] = BLACK
    liberties = count_liberties(board,BLACK)
    assert liberties[9][9] == 4


def test_liberties_stone_on_the_edge():
    board = empty_board()
    board[0][9] = BLACK
    liberties = count_liberties(board,BLACK)
    assert liberties[0][9] == 3


def test_liberties_stone_in_the_corner():
    board = empty_board()
    board[0][0] = BLACK
    liberties = count_liberties(board,BLACK)
    assert liberties[0][0] == 2


def test_liberties_connected_stones_share_the_count():
    board = empty_board()
    board[9][9] = BLACK
    board[9][10] = BLACK
    liberties = count_liberties(board,BLACK)
    assert liberties[9][9] == 6
    assert liberties[9][10] == 6


def test_liberties_enemy_stone_takes_one_away():
    board = empty_board()
    board[9][9] = BLACK
    board[9][10] = WHITE
    liberties = count_liberties(board,BLACK)
    assert liberties[9][9] == 3


def test_eye_in_the_middle():
    board = empty_board()
    board[8][9] = BLACK
    board[10][9] = BLACK
    board[9][8] = BLACK
    board[9][10] = BLACK
    eyes = find_eyes(board,BLACK)
    assert eyes[9][9] == 1


def test_eye_on_the_edge():
    board = empty_board()
    board[0][8] = BLACK
    board[0][10] = BLACK
    board[1][9] = BLACK
    eyes = find_eyes(board,BLACK)
    assert eyes[0][9] == 1


def test_eye_in_the_corner():
    board = empty_board()
    board[0][1] = BLACK
    board[1][0] = BLACK
    eyes = find_eyes(board,BLACK)
    assert eyes[0][0] == 1


def test_point_touching_enemy_is_not_an_eye():
    board = empty_board()
    board[8][9] = BLACK
    board[10][9] = BLACK
    board[9][8] = BLACK
    board[9][10] = WHITE
    eyes = find_eyes(board,BLACK)
    assert eyes[9][9] == 0


def test_connection_between_two_stones():
    board = empty_board()
    board[9][8] = BLACK
    board[9][10] = BLACK
    connections = find_connection(board,BLACK)
    assert connections[9][9] == 1


def test_no_connection_next_to_one_stone():
    board = empty_board()
    board[9][8] = BLACK
    connections = find_connection(board,BLACK)
    assert connections[9][9] == 0


def test_occupied_point_is_illegal():
    board = empty_board()
    board[9][9] = WHITE
    my_liberties = count_liberties(board,BLACK)
    enemy_liberties = count_liberties(board,WHITE)
    legal_moves = find_legal_moves(board,BLACK,NO_KO,my_liberties,enemy_liberties)
    assert legal_moves[9][9] == 0
    assert legal_moves[5][5] == 1


def test_suicide_is_illegal():
    #black playing in the corner would have no liberties and capture nothing
    board = empty_board()
    board[0][1] = WHITE
    board[1][0] = WHITE
    my_liberties = count_liberties(board,BLACK)
    enemy_liberties = count_liberties(board,WHITE)
    legal_moves = find_legal_moves(board,BLACK,NO_KO,my_liberties,enemy_liberties)
    assert legal_moves[0][0] == 0


def test_capture_is_legal_even_when_surrounded():
    #black at (1,0) is surrounded by white, but it takes the last liberty of the white corner stone
    board = empty_board()
    board[0][0] = WHITE
    board[0][1] = BLACK
    board[2][0] = WHITE
    board[1][1] = WHITE
    my_liberties = count_liberties(board,BLACK)
    enemy_liberties = count_liberties(board,WHITE)
    legal_moves = find_legal_moves(board,BLACK,NO_KO,my_liberties,enemy_liberties)
    assert legal_moves[1][0] == 1


def test_ko_point_is_illegal():
    board = empty_board()
    my_liberties = count_liberties(board,BLACK)
    enemy_liberties = count_liberties(board,WHITE)
    ko_point = np.uint16(9 * 19 + 9)
    legal_moves = find_legal_moves(board,BLACK,ko_point,my_liberties,enemy_liberties)
    assert legal_moves[9][9] == 0


def test_save_atari_escape():
    #black stone with one liberty left at (9,10), playing there gives it more
    board = empty_board()
    board[9][9] = BLACK
    board[8][9] = WHITE
    board[10][9] = WHITE
    board[9][8] = WHITE
    my_liberties = count_liberties(board,BLACK)
    save_atari = find_save_atari(board,BLACK,my_liberties)
    assert save_atari[9][10] == 1


def test_save_atari_run_that_still_has_one_liberty():
    #black runs from (10,0) to (10,1) but still has only one liberty
    board = empty_board()
    board[10][0] = BLACK
    board[9][0] = WHITE
    board[11][0] = WHITE
    board[9][1] = WHITE
    board[11][1] = WHITE
    my_liberties = count_liberties(board,BLACK)
    save_atari = find_save_atari(board,BLACK,my_liberties)
    assert save_atari[10][1] == 0


def test_won_black_to_move_black_won():
    position = make_basic_position(empty_board(),-1,0,361,[361,361,361,361,361,361,361,361,361,361])
    assert make_feature_planes(position).won == 1


def test_won_black_to_move_white_won():
    position = make_basic_position(empty_board(),-1,1,361,[361,361,361,361,361,361,361,361,361,361])
    assert make_feature_planes(position).won == 0


def test_won_white_to_move_black_won():
    position = make_basic_position(empty_board(),1,0,361,[361,361,361,361,361,361,361,361,361,361])
    assert make_feature_planes(position).won == 0


def test_won_white_to_move_white_won():
    position = make_basic_position(empty_board(),1,1,361,[361,361,361,361,361,361,361,361,361,361])
    assert make_feature_planes(position).won == 1


def test_no_ko_gives_empty_ko_plane():
    position = make_basic_position(empty_board(),-1,0,361,[361,361,361,361,361,361,361,361,361,361])
    assert np.count_nonzero(make_feature_planes(position).ko_point) == 0


def test_ko_point_is_on_the_ko_plane():
    position = make_basic_position(empty_board(),-1,0,67,[361,361,361,361,361,361,361,361,361,361])
    ko_plane = make_feature_planes(position).ko_point
    assert ko_plane[67 // 19][67 % 19] == 1
    assert np.count_nonzero(ko_plane) == 1


def test_last_move_is_on_the_last_history_plane():
    board = empty_board()
    board[3][3] = WHITE
    position = make_basic_position(board,-1,0,361,[361,361,361,361,361,361,361,361,361,60])
    history_planes = make_feature_planes(position).history
    assert history_planes[9][3][3] == 1
    assert np.count_nonzero(history_planes) == 1
