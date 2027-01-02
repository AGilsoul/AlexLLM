import sys
from pathlib import Path
import pytest
import random
import math


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "build" / "Release"))
sys.path.insert(0, str(ROOT))

import alexllm_ext as ax
from alextensor.Tensor import Tensor

# This makes sure every test using a device runs twice on both the CPU and GPU
@pytest.fixture(params=[ax.Device.CPU, ax.Device.GPU], ids=['cpu', 'gpu'])
def device(request):
    return request.param

def _random_list(shape: list) -> list:
    nested_data = list(random.choices(range(-101, 101), k=math.prod(shape)))
    cur_data = []
    # Go backwards through the shape
    for i in reversed(range(1, len(shape))):
        # Get the current shape size
        cur_shape = shape[i]
        cur_elem_counter = 0
        cur_cur_data = []
        # Now go through each element in the new groups
        for j in range(len(nested_data)):
            cur_elem_counter += 1
            cur_cur_data.append(nested_data[j])
            if cur_elem_counter == cur_shape:
                cur_data.append(cur_cur_data)
                cur_cur_data = []
                cur_elem_counter = 0
        nested_data = cur_data
        cur_data = []
    return nested_data

def _random_tensor(shape: list) -> Tensor:
    return Tensor(_random_list(shape))


@pytest.fixture(scope="session")
def random_tensor():
    return _random_tensor

@pytest.fixture(scope="session")
def random_list():
    return _random_list
