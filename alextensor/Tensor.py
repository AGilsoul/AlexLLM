import alexllm_ext as ax
from numbers import Number
import itertools
import math
import random
import numpy as np


def reshape_list(data: list, shape: list) -> list:
    """Reshapes a list into the given shape

    Args:
        data (list): List to reshape
        shape (list): Shape for list

    Returns:
        list: Reshaped list
    """
    # The way this works is
    # This goes in reverse order of the  shape
    # Groups the flat data in groups of size of the last shape
    # Then does it againg for each element in the regrouped list with the next from last shape size

    nested_data = data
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

class Tensor:
    """Tensor class
    """

    def __init__(self, data: list, device: ax.Device=ax.Device.CPU):
        """Builds a tensor from a given list. Shape is determined by the nesting structure of the data lists

        Args:
            data (list): Data to build tensor from
        """
        # First flatten the data
        flat_data = data
        while isinstance(flat_data[0], list):
            flat_data = list(itertools.chain.from_iterable(flat_data))

        # Calculate the shape
        self.shape = []
        cur_list = data
        while True:
            if isinstance(cur_list, list):
                self.shape.append(len(cur_list))
                cur_list = cur_list[0]
            else:
                break
        # Create the cpp tensor object, load the data
        self._tensor = ax._Tensor(self.shape, device)
        self._tensor.load(flat_data)
        self.strides = self._tensor.strides
        self.numel = self._tensor.numel
        self.device = device

    @classmethod
    def _tensor_init(cls, tensor: ax._Tensor) -> Tensor:
        ten = cls.__new__(cls)
        ten._tensor = tensor
        ten.shape = tensor.shape
        ten.strides = tensor.strides
        ten.numel = tensor.numel
        ten.device = tensor.device
        return ten

    # Basic manipulation methods
    
    def move_to_device(self):
        """Moves the tensor to the GPU
        """
        if (self.device == ax.Device.CPU):
            self._tensor = self._tensor.to_device()
            self.device = ax.Device.GPU

    def move_to_host(self):
        """Moves the tensor to the CPU
        """
        if (self.device == ax.Device.GPU):
            self._tensor = self._tensor.to_host()
            self.device = ax.Device.CPU

    def transpose(self, dim0: int, dim1: int) -> Tensor:
        """Returns the transpose of the current tensor

        Args:
            dim0 (int): First dimension to swap
            dim1 (int): Second dimension to swap

        Returns:
            Tensor: Transposed tensor
        """
        return Tensor._tensor_init(self._tensor.transpose(dim0, dim1))

    def expand(self, new_shape: list) -> Tensor:
        """Returns this tensor expanded with the given shape

        Args:
            new_shape (list): The new shape to expand to

        Returns:
            Tensor: The expanded tensor
        """
        return Tensor._tensor_init(self._tensor.expand(new_shape))

    def tolist(self) -> list:
        """Returns the data stored in the tensor as a nested list

        Returns:
            list: Stored data
        """
        return reshape_list(self._tensor.tolist(), self.shape)

    def __repr__(self) -> str:
        return f'Tensor(shape={self.shape}, device={self.device}):\n{self.tolist()}'


    # Computation methods

    def __add__(self, B: Tensor) -> Tensor:
        """Returns the result of this + B, elementwise

        Args:
            B (Tensor): Tensor to add

        Returns:
            Tensor: Result tensor
        """
        return self._tensor_init(ax.add_tensors(self._tensor, B._tensor))
    
    def __sub__(self, B: Tensor) -> Tensor:
        """Returns the result of this - B, elementwise

        Args:
            B (Tensor): Tensor to sub

        Returns:
            Tensor: Result tensor
        """
        return self._tensor_init(ax.sub_tensors(self._tensor, B._tensor))
    
    def __mul__(self, B: Tensor | Number) -> Tensor:
        """Returns the result of this * B, elementwise, or by a scalar B

        Args:
            B (Tensor | Number): Tensorl/Number to multiply

        Returns:
            Tensor: Result tensor
        """
        if isinstance(B, Number):
            return self._tensor_init(ax.scalar_mul_tensor(B, self._tensor))
        else:
            return self._tensor_init(ax.mul_tensors(self._tensor, B._tensor))

    def __rmul__(self, B) -> Tensor:
        return self.__mul__(B)

    def __truediv__(self, B: Tensor | Number) -> Tensor:
        """Returns the result of this / B, elementwise, or by a scalar b

        Args:
            B (Tensor | Number): Tensor to divide

        Returns:
            Tensor: Result tensor
        """
        if isinstance(B, Number):
            return self._tensor_init(ax.scalar_mul_tensor(1.0/B, self._tensor))
        else:
            return self._tensor_init(ax.div_tensors(self._tensor, B._tensor))

    def __rtruediv__(self, B):
        return self.__truediv__(B)

    def __matmul__(self, B: Tensor) -> Tensor:
        """Matrix multiplication of the last two dimensions of A and B

        Args:
            B (Tensor): Tensor to multiply by

        Returns:
            Tensor: Result tensor
        """
        return self._tensor_init(ax.matmul(self._tensor, B._tensor))

    def __neg__(self) -> Tensor:
        """Returns this tensor, negated

        Returns:
            Tensor: Result tensor
        """
        return self._tensor_init(ax.scalar_mul_tensor(-1, self._tensor))


def rand_tensor(shape: list, lo: float, hi: float) -> Tensor:
    numel = math.prod(shape)
    data = reshape_list([random.uniform(lo, hi) for _ in range(numel)], shape)
    return Tensor(data)
