import os
import random
from encoding_logic.binary_encoder import encode_game
import numpy as np
from numpy.typing import NDArray

TRAINING_DATA = "training_data/sgf/train"
OUTPUT = "training_data/encoded/train"

def get_all_files(folder: str) -> list[str]:
    game_groups = sorted(os.listdir(folder))               

    games_total: list[str] = []
    for game_group in game_groups:
        group_path = os.path.join(folder, game_group)                                          
        for game in sorted(os.listdir(group_path)):
            if game.endswith(".sgf"):
                games_total.append(os.path.join(group_path, game))  
    return games_total



def make_shards(folder: str, output: str, games_per_shard: int = 3000, max_shards: int | None = None) -> None:
    """encode games into bytes and then save them into shards"""
    all_games = get_all_files(folder)
    random.seed(0)  #so that if i stop wont make repeated shards
    random.shuffle(all_games)
    
    rng = np.random.default_rng(0)
    os.makedirs(output, exist_ok=True)

 
    shard_number = 0
    for start in range(0, len(all_games), games_per_shard): #to move the correct amount
        if max_shards is not None and shard_number >= max_shards:
            break
        
        section = all_games[start:start + games_per_shard]
 
        games: list[NDArray[np.uint8]] = []  
        failed = 0
        for path in section:
            try:
                with open(path, encoding="latin-1") as f:
                    text = f.read()
                rows = encode_game(text)
            except Exception:
                failed += 1                          # broken game, skip it
                continue
            if len(rows) > 0:
                games.append(rows)
 
        if not games:
            continue
        shard = np.concatenate(games)                # all games -> (positions, 92)
        shard = shard[rng.permutation(len(shard))]   # mix positions from all games
 
        path = os.path.join(output, f"shard_{shard_number:04d}.npy")
        np.save(path, shard)
        print(f"{path}: {len(games)} games, {len(shard)} positions, {failed} failed")
        shard_number += 1




if __name__ == "__main__":
    make_shards(TRAINING_DATA, OUTPUT, max_shards=0)
