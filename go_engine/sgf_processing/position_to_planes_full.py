from go_engine.custom_objects.basic_position import BasicPosition
from go_engine.sgf_processing.make_feature_planes import make_feature_planes
from go_engine.sgf_processing.encode import encode_into_binary
from go_engine.sgf_processing.decode_bits import decode_batch
import numpy as np
from numpy.typing import NDArray

def convert_to_planes(position:BasicPosition)->NDArray[np.float32]:
    featured_position = make_feature_planes(position)
    row = encode_into_binary(featured_position)
    rows = np.stack([row])
    planes,next_move,won = decode_batch(rows)
    return planes

