# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: hydrogen
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: .venv (3.14.10)
#     language: python
#     name: python3
# ---

# %%
import numpy as np
from encoding_logic.shard_decoder_bacther import decode_batch,batch_yielder
from cnn import CNN
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


# %%
#try no memorize one shard
def overfit(path:str,passes:int):
    shard = np.load(path)
    planes,moves,won = decode_batch(shard[:256]) #make a simple batch
    
    device = "cuda"
    
    keep = moves < 361                
    planes = planes[keep].to(device)
    moves = moves[keep].to(device)
    
    network = CNN().to(device)
    optimizer = torch.optim.Adam(network.parameters(),lr=0.001)

    for passe in range(passes+1):
        logits = network(planes)
        loss = F.cross_entropy(logits,moves)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


        if passe % 20 ==0: #so it only prints some and not all steps
            accuracy = (logits.argmax(dim=1) == moves)
            accuracy = accuracy.float().mean()
            print(f"passe number {passe} with loss of {loss.item()} and accuracy of {accuracy}")
        

# %%
overfit(path = "/home/joao/Desktop/go-engine/training_data/encoded/train/shard_0000.npy" , passes=100)

# %%
torch.cuda.is_available()


# %%
def train(folder:str,epoches:int = 1):
    device = "cuda"
    network = CNN().to(device)

    optimizer = torch.optim.Adam(network.parameters(),lr = 0.001)

    rng = np.random.default_rng(0)
    history = []
    passe = 0
    for epoche in range(epoches):
        total_loss = 0
        total_correct = 0
        total_seen = 0

        for planes,moves,won in batch_yielder(folder,rng=rng):
            
            keep = moves < 361           #i have not done pass , would crahs
            planes = planes[keep].to(device)
            moves = moves[keep].to(device)

            logits = network(planes)
            loss = F.cross_entropy(logits,moves)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_correct += (logits.argmax(dim=1) == moves).sum().item()
            total_seen += len(moves)
            passe += 1

            if passe % 20 == 0:
                print(f"epoch {epoche} step {passe}: "
                      f"loss {total_loss / 20}, "
                      f"accuracy {total_correct / total_seen}")
                history.append((passe, total_loss / 20, total_correct / total_seen))
                
                total_loss = 0.0
                total_correct = 0
                total_seen = 0

    torch.save(network.state_dict(), f"epoche number : ")
    print(f"epoch {epoche} finished")
    return network,history


# %%
network,history = train("/home/joao/Desktop/go-engine/training_data/encoded/train")

# %%
network

# %%
#basic loss and accuracy graphes 

steps = []
losses = []
acc = []
for step,loss,ac in history:
    steps.append(step)
    losses.append(loss)
    acc.append(ac)

figure, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
figure.suptitle("Loss and Accuracy in Training")
ax1.plot(steps, losses)
ax1.set_xlabel("step")
ax1.set_ylabel("loss")
ax2.plot(steps, acc)
ax2.set_xlabel("step")
ax2.set_ylabel("accuracy")
plt.show()

# %%
w = network.conv1.weight.detach().cpu()[:, 0]     # (64, 3, 3)
fig, axes = plt.subplots(8, 8, figsize=(8, 8))
for i, ax in enumerate(axes.flat):
    ax.imshow(w[i], cmap="RdBu")
    ax.axis("off")
plt.show()


# %%
def probability_map(network,shard,index):
    planes,moves,won = decode_batch(shard[index:index+1])

    network.eval()
    with torch.no_grad():
        probabilities = torch.softmax(network(planes.to("cuda"))[0], dim=0).cpu()

    plt.figure(figsize=(6,6))

    plt.imshow(probabilities[:361].reshape(19,19).numpy(),cmap="viridis")
    row, collumn = np.nonzero(planes[0, 0].numpy())
    plt.scatter(collumn, row, s=120, c="black", edgecolors="white", label="player to move")

    row, collumn = np.nonzero(planes[0, 1].numpy())
    plt.scatter(collumn, row, s=120, c="white", edgecolors="black", label="opponent")

    m = int(moves[0])
    if m < 361: 
        plt.scatter(m % 19, m // 19, marker="*", s=300, c="red", label="real move")
    plt.legend(loc="upper left")
    
    
shard = np.load("/home/joao/Desktop/go-engine/training_data/encoded/train/shard_0000.npy")
probability_map(network, shard, 324)


