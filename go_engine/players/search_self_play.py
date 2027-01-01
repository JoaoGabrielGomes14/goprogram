from go_engine.custom_objects.board import Board
from go_engine.network.cnn import CNN
from go_engine.network.load_state import load_state
from go_engine.paths import WEIGHTS_FOLDER,SEARCH_POSITIONS_FOLDER,SEARCH_VISITS_FOLDER
from go_engine.players.batched_self_play import boards_to_planes
from go_engine.players.monte_carlo_tree_search import Node,PlayerWithSearch
from go_engine.sgf_processing.encode import encode_into_binary
from go_engine.sgf_processing.make_feature_planes import make_feature_planes
import numpy as np
import torch

PASS = 361
MY_EYES_PLANE = 2
LEGAL_MOVES_PLANE = 4
NEXT_MOVE_START = 1538
WON_BYTE = 1540

WEIGHTS = WEIGHTS_FOLDER / "cnn_10x128_self_play_value.pt"
AMOUNT_OF_SHARDS = 20
GAMES_PER_SHARD = 128
AMOUNT_OF_SIMULATION = 100
AMOUNT_MOVES_PLAYABLE = 30
EXPLORATION_CONSTANT = 1.5
AMOUNT_RANDOM_MOVES = 30


def evaluate_many(player:PlayerWithSearch,boards:list[Board]):
    planes = boards_to_planes(boards)
    planes_tensor = torch.from_numpy(planes).to("cuda")

    with torch.no_grad():
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            policy_logits , value_logits = player.model(planes_tensor)

    scores = policy_logits.float()
    board_scores = scores[:,0:PASS]
    legal_points = planes_tensor[:,LEGAL_MOVES_PLANE].flatten(start_dim=1)
    my_eye_points = planes_tensor[:,MY_EYES_PLANE].flatten(start_dim=1)
    board_scores[legal_points == 0] = float("-inf")
    board_scores[my_eye_points == 1] = float("-inf")
    nothing_left_to_play = torch.isinf(board_scores).all(dim=1)
    scores[:,PASS] = float("-inf")
    scores[nothing_left_to_play,PASS] = 0.0

    top_scores , top_moves = torch.topk(scores,player.amount_moves_playable,dim=1)
    probabilities = torch.softmax(top_scores,dim=1).cpu().numpy()
    top_moves = top_moves.cpu().numpy()
    values = (2 * torch.sigmoid(value_logits[:,0].float()) - 1).cpu().numpy()

    all_priors = []
    for board_number in range(len(boards)):
        priors = {}
        for position_in_top in range(player.amount_moves_playable):
            probability = float(probabilities[board_number][position_in_top])
            if probability > 0:
                priors[int(top_moves[board_number][position_in_top])] = probability
        all_priors.append(priors)
    return all_priors , values


def search_many(player:PlayerWithSearch,boards:list[Board]) -> list[Node]:
    roots = []
    all_priors , values = evaluate_many(player,boards)
    for priors in all_priors:
        root = Node(1.0)
        player.expand(root,priors)
        roots.append(root)

    for simulation_number in range(player.amount_of_simulation):
        waiting_boards = []
        waiting_paths = []
        for game_number in range(len(boards)):
            node = roots[game_number]
            search_board = boards[game_number].copy()
            search_path = [node]
            while node.has_been_explored():
                move , node = player.select_child(node)
                search_board.play_move(move)
                search_path.append(node)

            if search_board.is_game_over():
                player.backup(search_path,player.game_result_value(search_board))
            else:
                waiting_boards.append(search_board)
                waiting_paths.append(search_path)

        if len(waiting_boards) > 0:
            all_priors , values = evaluate_many(player,waiting_boards)
            for waiting_number in range(len(waiting_boards)):
                search_path = waiting_paths[waiting_number]
                player.expand(search_path[-1],all_priors[waiting_number])
                player.backup(search_path,float(values[waiting_number]))

    return roots


def count_visits(root:Node):
    visits = np.zeros(362,dtype=np.uint16)
    for move in root.children:
        visits[move] = root.children[move].visit_count
    return visits


def play_games_with_search(player:PlayerWithSearch,amount_of_games:int):
    boards = []
    rows_of_games = []
    visits_of_games = []
    players_of_games = []
    for game_number in range(amount_of_games):
        boards.append(Board(handycap=[],max_moves=600,komi=7.5))
        rows_of_games.append([])
        visits_of_games.append([])
        players_of_games.append([])

    active_games = list(range(amount_of_games))
    while len(active_games) > 0:
        active_boards = []
        for game_number in active_games:
            active_boards.append(boards[game_number])
        roots = search_many(player,active_boards)

        still_active_games = []
        for active_number in range(len(active_games)):
            game_number = active_games[active_number]
            board = boards[game_number]
            visits = count_visits(roots[active_number])
            if board.moves_played < AMOUNT_RANDOM_MOVES:
                move = int(np.random.choice(362,p=visits / visits.sum()))
            else:
                move = int(visits.argmax())

            row = encode_into_binary(make_feature_planes(board.give_position()))
            row[NEXT_MOVE_START:NEXT_MOVE_START + 2] = np.array([move],dtype=np.uint16).view(np.uint8)
            rows_of_games[game_number].append(row)
            visits_of_games[game_number].append(visits)
            players_of_games[game_number].append(board.turn)

            board.play_move(move)
            if not board.is_game_over():
                still_active_games.append(game_number)
        active_games = still_active_games

    all_rows = []
    all_visits = []
    for game_number in range(amount_of_games):
        black_points , white_points = boards[game_number].count_score()
        if black_points > white_points:
            winner = -1
        else:
            winner = 1
        for position_number in range(len(rows_of_games[game_number])):
            row = rows_of_games[game_number][position_number]
            if players_of_games[game_number][position_number] == winner:
                row[WON_BYTE] = 1
            else:
                row[WON_BYTE] = 0
            all_rows.append(row)
            all_visits.append(visits_of_games[game_number][position_number])
    return np.stack(all_rows) , np.stack(all_visits)


if __name__ == "__main__":
    network = load_state(WEIGHTS,CNN())
    player = PlayerWithSearch(network,AMOUNT_MOVES_PLAYABLE,AMOUNT_OF_SIMULATION,EXPLORATION_CONSTANT)

    for shard_number in range(AMOUNT_OF_SHARDS):
        rows , visits = play_games_with_search(player,GAMES_PER_SHARD)
        np.save(SEARCH_POSITIONS_FOLDER / f"search_{shard_number:04d}.npy",rows)
        np.save(SEARCH_VISITS_FOLDER / f"search_{shard_number:04d}.npy",visits)
        print(f"shard {shard_number} done, {len(rows)} positions",flush=True)
