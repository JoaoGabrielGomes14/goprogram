from go_engine.sgf_processing.read_sgf import read_sgf
from go_engine.sgf_processing.make_shards import make_shards
from go_engine.custom_objects.game_in_sgf_structure import SGFGame
from multiprocessing import Pool
import numpy as np
from pathlib import Path
import os
import time


def write_one_shard(game_paths:list[Path],shard_path:Path):
    start_time = time.perf_counter()
    print(f"worker {os.getpid()} started {shard_path.name}",flush=True)
    games:list[SGFGame] = []
    for path in game_paths:
        game_text = read_sgf(path)
        if game_text is None:
            continue
        games.append(game_text)

    print(f"worker {os.getpid()} read {len(games)} games for {shard_path.name}, now encoding",flush=True)
    if len(games) > 0:
        make_shards(games,shard_path)
    end_time = time.perf_counter()
    print(f"worker {os.getpid()} finished {shard_path.name} in {end_time - start_time:.0f} seconds",flush=True)


class Preprocessor():
    def __init__(self,input_folder:Path,output_folder:Path,amount_games_per_shard:int,total_games:int,amount_processes:int):
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.amount_games_per_shard = amount_games_per_shard
        self.total_games = total_games
        self.amount_processes = amount_processes


    def write_all_shards(self):
        all_paths = sorted(self.input_folder.rglob("*.sgf"))
        all_paths = all_paths[:self.total_games]
        print(f"found {len(all_paths)} games",flush=True)

        jobs = []
        shard_number = 0
        for start in range(0,len(all_paths),self.amount_games_per_shard):
            game_paths = all_paths[start:start + self.amount_games_per_shard]
            shard_path = self.output_folder / f"shard_{shard_number:04d}.npy"
            jobs.append((game_paths,shard_path))
            shard_number += 1

        print(f"{len(jobs)} shards to write with {self.amount_processes} workers",flush=True)
        with Pool(self.amount_processes) as pool:
            pool.starmap(write_one_shard,jobs,chunksize=1)



