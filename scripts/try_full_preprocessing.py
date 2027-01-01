from go_engine.sgf_processing.preprocessing import Preprocessor
from go_engine.paths import SGF_FOLDER,ENCODED_TEST_FOLDER
import time
from pathlib import Path
import numpy as np

INPUT_PATH = SGF_FOLDER / "test"
OUTPUT_PATH = ENCODED_TEST_FOLDER
MAX_GAMES_PER_SHARD = 1000
AMOUNT_GAMES = 1000000000
WORKER_PROCESSES = 12

def main():
    start_time = time.perf_counter()
    
    print("Starting to preprocess")
    preprocessor = Preprocessor(INPUT_PATH,OUTPUT_PATH,MAX_GAMES_PER_SHARD,AMOUNT_GAMES,WORKER_PROCESSES)
    preprocessor.write_all_shards()

    end_time = time.perf_counter()
    total = (end_time-start_time)

    print(total)
    total_positions = 0
    for shard_path in OUTPUT_PATH.glob("*.npy"):
        shard = np.load(shard_path,mmap_mode="r")
        total_positions += shard.shape[0]
    print(total_positions)
    print(total / total_positions)

if __name__ == "__main__":
    main()


