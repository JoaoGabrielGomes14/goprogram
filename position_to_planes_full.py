from basic_position import BasicPosition
from make_feature_planes import make_feature_planes
from encode import encode_into_binary
from decode_bits import decode_batch
import numpy as np
from numpy.typing import NDArray

def convert_to_planes(position:BasicPosition)->NDArray[np.float32]:
    featured_position = make_feature_planes(position)
    row = encode_into_binary(featured_position)
    rows = np.stack([row])
    planes,next_move,won = decode_batch(rows)
    return planes

