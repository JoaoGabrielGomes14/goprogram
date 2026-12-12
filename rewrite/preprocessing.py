from rewrite.read_sgf import read_sgf
from rewrite.make_shards import make_shards
from rewrite.game_in_sgf_structure import SGFGame
import numpy as np
from pathlib import Path

class Preprocessor():
    def __init__(self,input_folder:Path,output_folder:Path,amount_games_per_shard:int,total_games:int):
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.amount_games_per_shard = amount_games_per_shard
        self.total_games = total_games


    def write_all_shards(self):
        games:list[SGFGame] = []
        shard_number = 0
        taken_games = 0

        for path in self.input_folder.rglob("*.sgf"):
            if taken_games >= self.total_games:
                break

            game_text = read_sgf(path)
            if game_text is None:
                continue

            games.append(game_text)
            taken_games += 1

            if len(games) >= self.amount_games_per_shard:
                make_shards(games,self.output_folder / f"shard_{shard_number:04d}.npy")
                shard_number += 1
                games = []

        if len(games) > 0:
            make_shards(games,self.output_folder / f"shard_{shard_number:04d}.npy")

