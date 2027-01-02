import alexllm_ext as ax
from alextensor.tensor import Tensor



# Forward prop operations

def relu(X: Tensor) -> Tensor:
    """ReLU activation function

    Args:
        X (Tensor): Input tensor

    Returns:
        Tensor: Activated output
    """
    return Tensor._tensor_init(ax.relu(X._tensor))

def softmax(X: Tensor) -> Tensor:
    """Softmax activation function

    Args:
        X (Tensor): Input tensor

    Returns:
        Tensor: Activated output
    """
    return Tensor._tensor_init(ax.softmax(X._tensor))

def cross_entropy(targets: Tensor, logits: Tensor) -> float:
    """Cross entropy loss

    Args:
        targets (Tensor): Target values shape=(...) in range [0, V)
        logits (Tensor): Output logits shape=(..., V)

    Returns:
        float: Loss
    """
    return ax.cross_entropy(targets._tensor, logits._tensor)


# Backprop operations

def sum_dim(X: Tensor, dim: int, keep_dim: bool=False) -> Tensor:
    """Sums a tensor along a specified dimension

    Args:
        X (Tensor): Input tensor
        dim (int): Dimension to sum along
        keep_dim (bool, optional): _description_. Defaults to False. If true, keeps the dimension in shape with a size of 1

    Returns:
        Tensor: Summed tensor
    """
    return Tensor._tensor_init(ax.sum_dim(X._tensor, dim, keep_dim))

def relu_grad(grad: Tensor, X: Tensor) -> Tensor:
    """Gradient of ReLU

    Args:
        grad (Tensor): Incoming gradient
        X (Tensor): Input tensor

    Returns:
        Tensor: Gradient w.r.t inputs
    """
    return Tensor._tensor_init(ax.relu_grad(grad, X._tensor))

def softmax_grad(grad: Tensor, X: Tensor) -> Tensor:
    """Gradient of softmax

    Args:
        grad (Tensor): Incoming gradient
        X (Tensor): Output of softmax

    Returns:
        Tensor: Gradient w.r.t. inputs
    """
    return Tensor._tensor_init(ax.softmax_grad(grad, X._tensor))

def cross_entropy_grad(targets: Tensor, logits: Tensor) -> Tensor:
    """Gradient of cross entropy

    Args:
        targets (Tensor): Target values shape=(...) in range [0, V)
        logits (Tensor): Output logits shape=(..., V)

    Returns:
        Tensor: Gradient w.r.t. logits
    """
    return Tensor._tensor_init(ax.cross_entropy_grad(targets._tensor, logits._tensor))

def sum_to_shape(grad: Tensor, shape: list) -> Tensor:
    """Sums gradient backwards through a broadcast

    Args:
        grad (Tensor): Incoming gradient
        shape (Tensor): Shape of the input before the broadcast

    Returns:
        Tensor: Summed gradients
    """
    return Tensor._tensor_init(ax.sum_to_shape(grad._tensor, shape))

def add_grad(grad: Tensor, A: Tensor, B: Tensor) -> ax.OpGrads:
    """Gradient from addition, just passes on gradient A + B

    Args:
        grad (Tensor): Incoming gradient
        A (Tensor): Input tensor A
        B (Tensor): Input tensor B

    Returns:
        ax.OpGrads: Gradients w.r.t inputs
    """
    return Tensor._tensor_init(ax.add_tensors_grad(grad, A._tensor, B._tensor))

def sub_grad(grad: Tensor, A: Tensor, B: Tensor) -> ax.OpGrads:
    """Gradient from subtraction A - B

    Args:
        grad (Tensor): Incoming gradient
        A (Tensor): Input tensor A
        B (Tensor): Input tensor B

    Returns:
        ax.OpGrads: Gradients w.r.t inputs
    """
    return Tensor._tensor_init(ax.sub_tensors_grad(grad, A._tensor, B._tensor))

def mul_grad(grad: Tensor, A: Tensor, B: Tensor) -> ax.OpGrads:
    """Gradient from elementwise multiplication A * B

    Args:
        grad (Tensor): Incoming gradient
        A (Tensor): Input tensor A
        B (Tensor): Input tensor B

    Returns:
        ax.OpGrads: Gradients w.r.t inputs
    """
    return Tensor._tensor_init(ax.mul_tensors_grad(grad, A._tensor, B._tensor))

def div_grad(grad: Tensor, A: Tensor, B: Tensor) -> ax.OpGrads:
    """Gradient from elementwise division A / B

    Args:
        grad (Tensor): Incoming gradient
        A (Tensor): Input tensor A
        B (Tensor): Input tensor B

    Returns:
        ax.OpGrads: Gradients w.r.t inputs
    """
    return Tensor._tensor_init(ax.div_tensors_grad(grad, A._tensor, B._tensor))

def matmul_grad(grad: Tensor, A: Tensor, B: Tensor) -> ax.OpGrads:
    """Gradient from matmul A @ B

    Args:
        grad (Tensor): Incoming gradient
        A (Tensor): Input tensor A
        B (Tensor): Input tensor B

    Returns:
        ax.OpGrads: Gradients w.r.t inputs
    """
    return Tensor._tensor_init(ax.matmul_grad(grad, A._tensor, B._tensor))

