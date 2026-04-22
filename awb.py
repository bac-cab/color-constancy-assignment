import numpy as np 


def GrayWorld(image: np.ndarray):
    """
    GrayWorld algorithm for automatic white balance.
    Args:
        image: Image (height, width, 3)
    Returns:
        white_point: Estimated white point multipliers normalized
            by the green channel, shape (3,)
    """
    white_point = image.mean(axis=(0, 1))
    return white_point / white_point[1]


def MaxRGB(image: np.ndarray):
    """
    MaxRGB algorithm for automatic white balance.
    Args:
        image: Image (height, width, 3)
    Returns:
        white_point: Estimated white point multipliers normalized
            by the green channel, shape (3,)
    """
    white_point = image.max(axis=(0, 1))
    return white_point / white_point[1]


def GrayEdge(image: np.ndarray):
    """
    Gray-Edge style AWB: average RGB on high-gradient pixels (luminance), then
    normalize by the green channel

    Args:
        image: Image (height, width, 3)

    Returns:
        white_point: Shape (3,), illuminant estimate normalized by green.
    """
    dx = np.gradient(image, axis=0)
    dy = np.gradient(image, axis=1)
    contrast = np.sum(dx**2 + dy**2, axis=-1)
    q = np.percentile(contrast, 99)
    edge_mask = contrast >= q
    white_point = image[edge_mask].mean(axis=(0))
    return white_point / white_point[1]
