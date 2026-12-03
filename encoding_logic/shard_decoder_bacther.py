###take in a bitmask and turn it into a tensor, make it fast so taht its not being the  barrier on trainability
###it gives tuple of tensor, Batch size(256 for now), depth(3), 19,19 

from numpy.typing import NDArray
import torch
import numpy as np
import os
MOVE_BITS: NDArray[np.int64] = np.arange(8, -1, -1) 

#shard = np.load("training_data/encoded/train/shard_0000.npy")

#batch = shard[:256]


def decode_batch(position: NDArray[np.uint8]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = np.unpackbits(position,axis=1)

    my_stones = encoded[:,:361].reshape(-1,19,19)
    enemy_stones = encoded[:,361:722].reshape(-1,19,19)

    planes = np.stack([my_stones,enemy_stones],axis=1).astype(np.float32)
        

    moves = encoded[:, 722:731].astype(np.int64) @ (1 << MOVE_BITS)   
    won   = encoded[:, 731].astype(np.float32)                        

    return torch.from_numpy(planes),torch.from_numpy(moves),torch.from_numpy(won)


def batch_yielder(folder: str,batch_size: int = 256,rng: np.random.Generator | None = np.random.default_rng(0)):
    """give batches until end of epoch"""
    shards = sorted(os.path.join(folder, name) for name in os.listdir(folder))

    rng.shuffle(shards)                                  

    for path in shards:
        data = np.load(path)                        
        rng.shuffle(data)                                

        for start in range(0, len(data) - batch_size + 1, batch_size):
            yield decode_batch(data[start:start + batch_size])