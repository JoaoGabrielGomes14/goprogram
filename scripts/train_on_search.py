from go_engine.network.cnn import CNN
from go_engine.network.load_state import load_state
from go_engine.paths import SEARCH_POSITIONS_FOLDER,SEARCH_VISITS_FOLDER,WEIGHTS_FOLDER,METRICS_FOLDER
from go_engine.sgf_processing.decode_bits import decode_batch
import numpy as np
import torch
import torch.nn.functional as F

OLD_WEIGHTS = WEIGHTS_FOLDER / "cnn_10x128_self_play_value.pt"
NEW_WEIGHTS = WEIGHTS_FOLDER / "cnn_10x128_search.pt"
AMOUNT_TEST_SHARDS = 2
BATCH_SIZE = 512
LEARNING_RATE = 0.0001
AMOUNT_EPOCHES = 2


def find_loss(network,rows,visits):
    planes , next_move , winner = decode_batch(rows)
    planes_tensor = torch.from_numpy(planes).to("cuda")
    winner_tensor = torch.from_numpy(winner).to("cuda")
    visits_tensor = torch.from_numpy(visits.astype(np.float32)).to("cuda")
    policy_target = visits_tensor / visits_tensor.sum(dim=1,keepdim=True)
    value_mask = torch.rand(len(winner_tensor),device="cuda") < 0.05

    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        policy_logits , value_logit = network(planes_tensor)
        policy_loss = F.cross_entropy(policy_logits,policy_target)
        value_loss = F.binary_cross_entropy_with_logits(value_logit[:,0][value_mask],winner_tensor[value_mask])
    return policy_loss , value_loss


def test_policy(network,test_names):
    losses = []
    with torch.no_grad():
        for name in test_names:
            rows = np.load(SEARCH_POSITIONS_FOLDER / name)
            visits = np.load(SEARCH_VISITS_FOLDER / name)
            for start in range(0,len(rows) - BATCH_SIZE + 1,BATCH_SIZE):
                policy_loss , value_loss = find_loss(network,rows[start:start + BATCH_SIZE],visits[start:start + BATCH_SIZE])
                losses.append(policy_loss.item())
    return sum(losses) / len(losses)


if __name__ == "__main__":
    shard_names = []
    for path in sorted(SEARCH_POSITIONS_FOLDER.glob("*.npy")):
        shard_names.append(path.name)
    test_names = shard_names[0:AMOUNT_TEST_SHARDS]
    train_names = shard_names[AMOUNT_TEST_SHARDS:]

    network = load_state(OLD_WEIGHTS,CNN())
    optimizer = torch.optim.Adam(params=network.parameters(),lr=LEARNING_RATE)
    test_losses = [test_policy(network,test_names)]
    print(f"before training: test policy loss {test_losses[0]:.4f}",flush=True)

    random_generator = np.random.default_rng(67)
    for epoch in range(AMOUNT_EPOCHES):
        for name in train_names:
            rows = np.load(SEARCH_POSITIONS_FOLDER / name)
            visits = np.load(SEARCH_VISITS_FOLDER / name)
            order = random_generator.permutation(len(rows))
            for start in range(0,len(rows) - BATCH_SIZE + 1,BATCH_SIZE):
                chosen = order[start:start + BATCH_SIZE]
                policy_loss , value_loss = find_loss(network,rows[chosen],visits[chosen])
                loss = policy_loss + 0.25 * value_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        test_losses.append(test_policy(network,test_names))
        print(f"epoch {epoch}: test policy loss {test_losses[-1]:.4f}",flush=True)
        torch.save(network.state_dict(),NEW_WEIGHTS)
        np.save(METRICS_FOLDER / "search_policy_test_loss.npy",test_losses)