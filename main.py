import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent/"build"/"Release"))

import alexllm_ext as ax

def main():
    A = ax._Tensor([2, 3], ax.Device.GPU)
    A.load([1, 2, 3, 4, 5, 6])
    B = ax._Tensor([3, 2], ax.Device.GPU)
    B.load([7, 8, 9, 10, 11, 12])

    C = ax.matmul(A, B)
    print(C.tolist())


if __name__ == '__main__':
    main()