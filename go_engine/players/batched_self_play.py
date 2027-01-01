from go_engine.custom_objects.board import Board
from go_engine.network.cnn import CNN
from go_engine.network.load_state import load_state
from go_engine.custom_objects.game_in_sgf_structure import SGFGame
from go_engine.sgf_processing.make_feature_planes import make_feature_planes
from go_engine.sgf_processing.encode import encode_into_binary
from go_engine.sgf_processing.decode_bits import decode_batch
from go_engine.sgf_processing.make_shards import make_shards
from go_engine.paths import SELF_PLAY_SHARDS_FOLDER,WEIGHTS_FOLDER
from pathlib import Path
import numpy as np
import torch

PASS = 361
MY_EYES_PLANE = 2
LEGAL_MOVES_PLANE = 4


def boards_to_planes(boards:list[Board]):
    rows = []
    for board in boards:
        position = board.give_position()
        featured_position = make_feature_planes(position)
        row = encode_into_binary(featured_position)
        rows.append(row)

    planes , next_moves , won = decode_batch(np.stack(rows))
    return planes


def choose_moves(model:CNN,boards:list[Board],amount_moves_playable:int) -> list[int]:
    planes = boards_to_planes(boards)
    planes_tensor = torch.from_numpy(planes).to("cuda")

    with torch.no_grad():
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            policy_logits , value_logits = model(planes_tensor)

    scores = policy_logits.float()
    board_scores = scores[:,0:PASS]

    legal_points = planes_tensor[:,LEGAL_MOVES_PLANE].flatten(start_dim=1)
    my_eye_points = planes_tensor[:,MY_EYES_PLANE].flatten(start_dim=1)
    board_scores[legal_points == 0] = float("-inf")
    board_scores[my_eye_points == 1] = float("-inf")

    nothing_left_to_play = torch.isinf(board_scores).all(dim=1)
    scores[:,PASS] = float("-inf")
    scores[nothing_left_to_play,PASS] = 0.0

    top_scores , top_moves = torch.topk(scores,amount_moves_playable,dim=1)
    probabilities = torch.softmax(top_scores,dim=1)
    choices = torch.multinomial(probabilities,1)

    top_moves = top_moves.cpu().numpy()
    choices = choices.cpu().numpy()

    moves = []
    for board_number in range(len(boards)):
        choice = choices[board_number][0]
        moves.append(int(top_moves[board_number][choice]))
    return moves


def board_to_game(board:Board) -> SGFGame:
    black_points , white_points = board.count_score()
    if black_points > white_points:
        winner = np.uint8(0)
    else:
        winner = np.uint8(1)

    moves = []
    for move in board.history[10:]:
        moves.append(np.uint16(move))

    return SGFGame(winner=winner,komi=np.float16(board.komi),handycap=[],moves=moves)


def play_many_games(model:CNN,amount_of_games:int,amount_moves_playable:int) -> list[SGFGame]:
    model.eval()
    active_boards = []
    for game_number in range(amount_of_games):
        active_boards.append(Board(handycap=[],max_moves=600,komi=7.5))
    finished_games = []
    while len(active_boards) > 0:
        moves = choose_moves(model,active_boards,amount_moves_playable)

        still_active_boards = []
        for board_number in range(len(active_boards)):
            board = active_boards[board_number]
            board.play_move(moves[board_number])
            if board.is_game_over():
                finished_games.append(board_to_game(board))
            else:
                still_active_boards.append(board)
        active_boards = still_active_boards

    return finished_games

if __name__ == "__main__":
    print("Starting")
    model = load_state(WEIGHTS_FOLDER / "cnn_10x128_long_run.pt",CNN())
    print("model defined")
    shards_folder = SELF_PLAY_SHARDS_FOLDER
    print("shards found")
    shards_folder.mkdir(exist_ok=True)
    print("there is a folder to put the shards")

    for shard_number in range(200):
        games = play_many_games(model,amount_of_games=512,amount_moves_playable=5)
        make_shards(games,shards_folder / f"self_play_{shard_number:04d}.npy")
        print(f"shard {shard_number} done",flush=True)
