import numpy as np
from go_engine.sgf_processing.play_game import PlayGame
from go_engine.custom_objects.game_in_sgf_structure import SGFGame
from go_engine.sgf_processing.make_feature_planes import make_feature_planes
from go_engine.sgf_processing.encode import encode_into_binary
from pathlib import Path

NO_MORE_MOVES = np.uint16(362)

def make_shards(games:list[SGFGame],write_path:Path)->None:
    rows = []


    for game_settings in games:
        game = PlayGame(game_settings)
        position = game.give_position()

        while position.next_play != NO_MORE_MOVES:
            featured_position = make_feature_planes(position)
            encoded_position = encode_into_binary(featured_position)
            rows.append(encoded_position)
            position = game.play_move()


    shard = np.stack(rows)

    random_generator = np.random.default_rng(67)
    shufled = random_generator.permutation(len(shard))
    shard = shard[shufled]

    np.save(write_path,shard)



