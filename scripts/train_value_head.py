from go_engine.network.cnn import CNN
from go_engine.network.load_state import load_state
from go_engine.sgf_processing.decode_bits import batch_yielder
from go_engine.paths import SELF_PLAY_SHARDS_FOLDER,WEIGHTS_FOLDER,METRICS_FOLDER
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

SHARDS_PATH = SELF_PLAY_SHARDS_FOLDER
OLD_WEIGHTS = WEIGHTS_FOLDER / "cnn_10x128_long_run.pt"
NEW_WEIGHTS = WEIGHTS_FOLDER / "cnn_10x128_self_play_value.pt"
AMOUNT_TEST_SHARDS = 10
BATCH_SIZE = 10240
TEST_BATCH_SIZE = 512
SHARDS_PER_GROUP = 10
FRACTION_KEPT = 0.05
LEARNING_RATE = 0.001
AMOUNT_EPOCHES = 3


def test_value_head(network:CNN,test_paths:list[Path]):
    total_loss = 0.0
    total_accuracy = 0.0
    batch_count = 0

    with torch.no_grad():
        for planes , next_move , winner in batch_yielder(test_paths,TEST_BATCH_SIZE,0,1):
            planes_tensor = torch.from_numpy(planes).to("cuda")
            winner_tensor = torch.from_numpy(winner).to("cuda")

            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                policy_logits , value_logit = network(planes_tensor)
                value_loss = F.binary_cross_entropy_with_logits(value_logit[:,0],winner_tensor)

            predicted_winner = (value_logit[:,0] > 0).float()
            total_loss += value_loss.item()
            total_accuracy += (predicted_winner == winner_tensor).float().mean().item()
            batch_count += 1

    return total_loss / batch_count , total_accuracy / batch_count


if __name__ == "__main__":
    print("starting")
    shards_paths = sorted(SHARDS_PATH.glob("*.npy"))
    test_paths = shards_paths[0:AMOUNT_TEST_SHARDS]
    train_paths = shards_paths[AMOUNT_TEST_SHARDS:]
    print("starting network")
    network = load_state(OLD_WEIGHTS,CNN())
    for name , parameter in network.named_parameters():
        if "value" not in name:
            parameter.requires_grad = False
    optimizer = torch.optim.Adam(params=network.parameters(),lr=LEARNING_RATE)

    test_loss , test_accuracy = test_value_head(network,test_paths)
    print(f"before training: test loss {test_loss:.4f} , test accuracy {test_accuracy:.4f}")

    train_loss_list = []
    test_loss_list = [test_loss]
    test_accuracy_list = [test_accuracy]
    print("starting to train")
    random_generator = np.random.default_rng(67)
    for epoch in range(AMOUNT_EPOCHES):
        train_loss = 0.0
        batch_count = 0

        for planes , next_move , winner in batch_yielder(train_paths,BATCH_SIZE,epoch,SHARDS_PER_GROUP):
            kept = random_generator.random(len(winner)) < FRACTION_KEPT
            planes_tensor = torch.from_numpy(planes[kept]).to("cuda")
            winner_tensor = torch.from_numpy(winner[kept]).to("cuda")

            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                policy_logits , value_logit = network(planes_tensor)
                value_loss = F.binary_cross_entropy_with_logits(value_logit[:,0],winner_tensor)

            optimizer.zero_grad()
            value_loss.backward()
            optimizer.step()

            train_loss += value_loss.item()
            train_loss_list.append(value_loss.item())
            batch_count += 1

        test_loss , test_accuracy = test_value_head(network,test_paths)
        print(f"epoch {epoch}: train loss {train_loss / batch_count:.4f} , test loss {test_loss:.4f} , test accuracy {test_accuracy:.4f}")
        torch.save(network.state_dict(),NEW_WEIGHTS)

        test_loss_list.append(test_loss)
        test_accuracy_list.append(test_accuracy)
        np.save(METRICS_FOLDER / "value_train_loss.npy",train_loss_list)
        np.save(METRICS_FOLDER / "value_test_loss.npy",test_loss_list)
        np.save(METRICS_FOLDER / "value_test_accuracy.npy",test_accuracy_list)
        print("finihsed this epoch")
    print("all finished")
