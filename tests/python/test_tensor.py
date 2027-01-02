import pytest
from alextensor.Tensor import Tensor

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



