import numpy as np
from numpy.typing import NDArray

STORED_PLANES = 34
STORED_BITS = STORED_PLANES * 361
PACKED_BYTES = 1535
PLAYER_BYTE = 1535
KOMI_START = 1536
NEXT_MOVE_START = 1538
WON_BYTE = 1540
PASS = 361



def decode_batch(rows:NDArray)->tuple[NDArray,NDArray,NDArray]:
    batch_size = len(rows)

    packed_planes = rows[:,0:PACKED_BYTES]
    all_bits = np.unpackbits(packed_planes,axis=1)
    bits = all_bits[:,0:STORED_BITS]

    stored_planes = bits.reshape(batch_size,STORED_PLANES,19,19)
    stored_planes = stored_planes.astype(np.float32)

    player_values = rows[:,PLAYER_BYTE]
    player_values = player_values.astype(np.float32)
    
    komi_bytes = rows[:,KOMI_START:KOMI_START + 2]
    komi_bytes = komi_bytes.copy()
    komi_values = komi_bytes.view(np.float16)
    komi_values = komi_values[:,0]
    komi_values = komi_values.astype(np.float32)
    komi_values = komi_values / 10 #to make it have a reasonable value compared to the other planes.


    next_move_bytes = rows[:,NEXT_MOVE_START:NEXT_MOVE_START + 2]
    next_move_bytes = next_move_bytes.copy()
    next_move = next_move_bytes.view(np.uint16)
    next_move = next_move[:,0]
    next_move = next_move.astype(np.int64)

    won = rows[:,WON_BYTE]
    won = won.astype(np.float32)

    player_planes = np.zeros((batch_size,1,19,19),dtype=np.float32)
    komi_planes = np.zeros((batch_size,1,19,19),dtype=np.float32)
    for position_number in range(batch_size):
        player_planes[position_number] = player_values[position_number]
        komi_planes[position_number] = komi_values[position_number]

    planes = np.concatenate([stored_planes,player_planes,komi_planes],axis=1)
    return planes,next_move,won





def batch_yielder(shard_paths:list[Path],batch_size:int,seed:int,shards_per_group:int):
    random_generator = np.random.default_rng(seed)
    shard_order = random_generator.permutation(len(shard_paths))

    for group_start in range(0,len(shard_order),shards_per_group):
        group_shards = []
        for shard_index in shard_order[group_start:group_start + shards_per_group]:
            group_shards.append(np.load(shard_paths[shard_index]))
        group = np.concatenate(group_shards)
        row_order = random_generator.permutation(len(group))

        for start in range(0,len(group) - batch_size + 1,batch_size):
            rows = group[row_order[start:start + batch_size]]
            planes,next_move,won = decode_batch(rows)
            yield planes,next_move,won
