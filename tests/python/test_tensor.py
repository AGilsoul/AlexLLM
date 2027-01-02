import pytest
import operator
from alextensor.tensor import Tensor

@pytest.mark.parametrize(
        'data, shape',
        [
            ([1, 2, 3], [3]),
            ([
                [1],
                [2],
                [3]
            ], [3, 1]),
            ([
                [1, 2, 3],
                [4, 5, 6]
            ], [2, 3]),
            ([
                [1, 2],
                [3, 4],
                [5, 6]
            ], [3, 2]),
            ([
                [
                    [1, 2, 3],
                    [4, 5, 6]
                ],
                [
                    [7, 8, 9],
                    [10, 11, 12]
                ],
            ], [2, 2, 3])
            
            
            
            
            ])
def test_tensor_class_shape(device, data, shape):
    A = Tensor(data, device=device)
    assert(A.shape == shape)


@pytest.mark.parametrize(
        'shape',
        [[2, 3], [3, 2], [3], [3, 1], [2, 2, 3], [5, 6, 7, 2]]
)
def test_tensor_round_trip(device, random_list, shape):
    rand_list = random_list(shape)
    rand_tens = Tensor(rand_list, device=device)
    assert(rand_tens.tolist() == rand_list)

@pytest.mark.parametrize(
        'data, dataT, dim0, dim1',
        [
            ([[1.0, 2.0, 3.0]], 
            [
                [1.0],
                [2.0],
                [3.0]
            ], 0, 1),
            ([
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0]
            ],
            [
                [1.0, 4.0],
                [2.0, 5.0],
                [3.0, 6.0]
            ], 0, 1)
        ]
)
def test_transpose(device, data, dataT, dim0, dim1):
    ten1 = Tensor(data, device=device)
    tenT1 = ten1.transpose(dim0, dim1)
    assert(tenT1.tolist() == dataT)
    ten2 = Tensor(dataT, device=device)
    tenT2 = ten2.transpose(dim0, dim1)
    assert(tenT2.tolist() == data)


def test_elementwise(device):
    ten_a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device)
    ten_b = Tensor([[2.0, 4.0, 8.0], [1.0, 2.0, 4.0]], device=device)

    assert((ten_a + ten_b).tolist() == [[3.0, 6.0, 11.0], [5.0, 7.0, 10.0]])
    assert((ten_a - ten_b).tolist() == [[-1.0, -2.0, -5.0], [3.0, 3.0, 2.0]])
    assert((ten_a * ten_b).tolist() == [[2.0, 8.0, 24.0], [4.0, 10.0, 24.0]])
    assert((ten_a / ten_b).tolist() == [[0.5, 0.5, 0.375], [4.0, 2.5, 1.5]])

def test_matmul(device):
    ten_a = Tensor(
        [
            [
                [ 1,  2, 3],
                [ 4,  5, 6]
            ],
            [
                [-1,  0, 2],
                [ 3, -2, 1]
            ]
        ], device=device
    )
    ten_b = Tensor(
        [
            [1, 0],
            [2, 1],
            [0, 3]
        ], device=device
    )
    assert((ten_a @ ten_b).tolist() == [[[5.0, 11.0], [14.0, 23.0]], [[-1.0, 6.0], [-1.0, 1.0]]])
    assert((ten_a @ ten_b.transpose(0,1).transpose(0,1)).tolist() == [[[5.0, 11.0], [14.0, 23.0]], [[-1.0, 6.0], [-1.0, 1.0]]])