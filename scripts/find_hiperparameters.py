# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: hydrogentrain
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: .venv (3.14.10)
#     language: python
#     name: python3
# ---

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import math
from go_engine.custom_objects.basic_position import BasicPosition
from go_engine.network.cnn import CNN
from go_engine.sgf_processing.decode_bits import decode_batch,batch_yielder
from go_engine.custom_objects.featured_position import FeaturedPosition
from go_engine.custom_objects.game_in_sgf_structure import SGFGame
from go_engine.sgf_processing.make_feature_planes import make_feature_planes
from go_engine.sgf_processing.make_shards import make_shards
from go_engine.sgf_processing.play_game import PlayGame
from go_engine.sgf_processing.read_sgf import read_sgf
from go_engine.paths import ENCODED_FOLDER,ENCODED_TEST_FOLDER,WEIGHTS_FOLDER,CHECKPOINTS_FOLDER,METRICS_FOLDER
torch.cuda.is_available()
import time

#this is so weird because it came from neovim plugin
# %%
BATCH_SIZE = 512
BATCHES_TEST_SIZE = 1000000000000
LEARNING_RATE = 0.001
SHARDS_PATH = ENCODED_FOLDER
AMOUNT_EPOCHES = 1
TRAINING_TIME = 360000000000000

# %%
shards_paths = sorted(SHARDS_PATH.rglob("*.npy"))

torch.manual_seed(67)
network = CNN().to("cuda")
optimizer = torch.optim.Adam(params=network.parameters(),lr=LEARNING_RATE)
total_positions = 0
for shard_path in shards_paths:
    total_positions += len(np.load(shard_path,mmap_mode="r"))
total_batches = total_positions // BATCH_SIZE * AMOUNT_EPOCHES
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=total_batches)
network.train()

# %%
batch_count = 0
total_loss = 0.0
total_correct = 0
total_positions = 0
start_time = time.perf_counter()

# %%

policy_loss_list = []
value_loss_list = []
total_loss_list = []
accuracy_list = []

# %%
start_time = time.perf_counter()
for epoch in range(AMOUNT_EPOCHES):
    for planes , next_move , winner in batch_yielder(shards_paths,BATCH_SIZE,epoch,20):
        planes_tensor = torch.from_numpy(planes).to("cuda")
        next_move_tensor = torch.from_numpy(next_move).to("cuda")
        winner_tensor = torch.from_numpy(winner).to("cuda")

        value_mask = torch.rand(len(winner_tensor),device="cuda") < 0.05

        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            policy_logits , value_logit = network(planes_tensor)
            policy_loss = F.cross_entropy(policy_logits,next_move_tensor)
            value_loss = F.binary_cross_entropy_with_logits(value_logit[:,0][value_mask],winner_tensor[value_mask])
            loss = policy_loss + 0.25 * value_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss_list.append(loss.item())
        value_loss_list.append(value_loss.item())
        policy_loss_list.append(policy_loss.item())
        predicted_moves = policy_logits.argmax(dim=1)
        accuracy_list.append((predicted_moves == next_move_tensor).float().mean().item())



        if batch_count % 10000 == 0:
            torch.save(network.state_dict(),CHECKPOINTS_FOLDER / f"cnn_10x128_long_run_{batch_count}.pt")
        batch_count += 1
        if batch_count % 200 == 0:
            average_loss = sum(total_loss_list[-200:]) / 200
            scheduler.step(average_loss)
        time_now = time.perf_counter()
        if (time_now-start_time > TRAINING_TIME):
            break
        if batch_count >= BATCHES_TEST_SIZE:
            break

torch.save(network.state_dict(),WEIGHTS_FOLDER / "cnn_10x128_long_run.pt")
np.save(METRICS_FOLDER / "train_policy_loss.npy",policy_loss_list)
np.save(METRICS_FOLDER / "train_value_loss.npy",value_loss_list)
np.save(METRICS_FOLDER / "train_accuracy.npy",accuracy_list)
# %%
plt.plot(value_loss_list)
#at this point its just random noise, will need more data!

# %%
plt.plot(total_loss_list)
plt.plot(policy_loss_list)

running_average = []
total = 0
for batch_number in range(len(total_loss_list)):
    total += total_loss_list[batch_number]
    running_average.append(total / (batch_number + 1))
plt.plot(running_average)


# %%
torch.save(network.state_dict(),WEIGHTS_FOLDER / "cnn_10x128_10000_batches.pt") #if im testing, dont save and overwrite the trained weights


# %%

def load_state(location,model=CNN()):
    network = model
    network .load_state_dict(torch.load(location,map_location="cuda"))
    network = network.to("cuda")
    network.eval()
    return network

network = load_state(WEIGHTS_FOLDER / "cnn_10x128_long_run.pt") #if i want to get the done weights

# %%
policy_loss_list_val = []
value_loss_list_val = []
total_loss_list_val = []
accuracy_list_val = []
value_accuracy_list_val = []

test_paths = sorted(ENCODED_TEST_FOLDER.glob("*.npy"))

network.eval()
with torch.no_grad():
    for planes , next_move , winner in batch_yielder(test_paths,BATCH_SIZE,0,1):
        planes_tensor = torch.from_numpy(planes).to("cuda")
        next_move_tensor = torch.from_numpy(next_move).to("cuda")
        winner_tensor = torch.from_numpy(winner).to("cuda")

        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            policy_logits , value_logit = network(planes_tensor)
            policy_loss = F.cross_entropy(policy_logits,next_move_tensor)
            value_loss = F.binary_cross_entropy_with_logits(value_logit[:,0],winner_tensor)
            loss = policy_loss + 0.25 * value_loss

        total_loss_list_val.append(loss.item())
        value_loss_list_val.append(value_loss.item())
        policy_loss_list_val.append(policy_loss.item())
        predicted_moves = policy_logits.argmax(dim=1)
        accuracy_list_val.append((predicted_moves == next_move_tensor).float().mean().item())

        predicted_winner = (value_logit[:,0] > 0).float()
        value_accuracy_list_val.append((predicted_winner == winner_tensor).float().mean().item())

network.train()



# %%
plt.plot(total_loss_list_val)
plt.plot(policy_loss_list_val)

running_average = []
total = 0
for batch_number in range(len(policy_loss_list_val)):
    total += policy_loss_list_val[batch_number]
    running_average.append(total / (batch_number + 1))
plt.plot(running_average)

# %%
plt.plot(value_loss_list_val) #just random at this point....

running_average = []
total = 0
for batch_number in range(len(value_loss_list_val)):
    total += value_loss_list_val[batch_number]
    running_average.append(total / (batch_number + 1))

plt.plot(running_average)

# %%
plt.plot(value_accuracy_list_val) #just random at this point....

running_average = []
total = 0
for batch_number in range(len(value_accuracy_list_val)):
    total += value_accuracy_list_val[batch_number]
    running_average.append(total / (batch_number + 1))

plt.plot(running_average)

# %%
plt.plot(accuracy_list_val)

running_average = []
total = 0
for batch_number in range(len(accuracy_list_val)):
    total += accuracy_list_val[batch_number]
    running_average.append(total / (batch_number + 1))

plt.plot(running_average)
#YAAAAIIII

# %%
#bacth size 0256  , lr , 0.001  , 10 lyerts 128 channels -> acc avr : 0.420   pl loss : 2.3
#bacth size 0512  , lr , 0.001  , 10 layers 128 channels -> acc avr : 0.410   pl loss : 2.3
#bacth size 1024  , lr , 0.001  , 10 layers 128 channels -> acc avr : 0.405   pl loss : 2.4
#https://jonathan-hui.medium.com/monte-carlo-tree-search-mcts-in-alphago-zero-8a403588276a
