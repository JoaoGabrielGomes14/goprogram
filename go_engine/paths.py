from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

TRAINING_DATA_FOLDER = PROJECT_FOLDER / "training_data"
SGF_FOLDER = TRAINING_DATA_FOLDER / "sgf"
ENCODED_FOLDER = TRAINING_DATA_FOLDER / "encoded"
ENCODED_TEST_FOLDER = TRAINING_DATA_FOLDER / "encoded_test"
SELF_PLAY_SHARDS_FOLDER = TRAINING_DATA_FOLDER / "self_play_shards"

WEIGHTS_FOLDER = PROJECT_FOLDER / "tensors"
CHECKPOINTS_FOLDER = WEIGHTS_FOLDER / "first_overall_training_checkpoints"
METRICS_FOLDER = PROJECT_FOLDER / "metrics"

#so that saving never fails because of a missing folder
for folder in [SELF_PLAY_SHARDS_FOLDER,CHECKPOINTS_FOLDER,METRICS_FOLDER]:
    folder.mkdir(parents=True,exist_ok=True)
