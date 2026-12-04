"""DSR-V using the Hermite expansion through order 2, 3 or 4."""

import torch


# Eq. (4), evaluated on SIGReg's 17-point trapezoid grid from 0 to 3.
MEAN_WEIGHT = 0.4823974141447386
SECOND_MOMENT_WEIGHT = 0.12059211705565787
# 2 * integral t^p exp(-3 t^2 / 2) dt on the same grid, for p = 6 and 8.
WEIGHT_T6 = 0.8036933396540963
WEIGHT_T8 = 1.8730508701563442


def _higher_order_terms(z, order, mean_term, second_term):
    # m_pq = E_a[mean((z @ a)^p) * mean((z @ a)^q)] for a uniform unit direction.
    # Spherical moments depend only on the two squared lengths and their dot product.
    k = z.shape[-1]
    gram = z @ z.transpose(-1, -2)
    norm2 = gram.diagonal(dim1=-2, dim2=-1)
    right_norm2 = norm2.unsqueeze(-2)
    norm_product = norm2.unsqueeze(-1) * right_norm2
    dot2 = gram.square()
    pair = (-2, -1)
    d4 = k * (k + 2)
    d6 = d4 * (k + 4)
    m13 = 3 * (gram * right_norm2).mean(pair) / d4
    m33 = ((9 * norm_product + 6 * dot2) * gram).mean(pair) / d6

    # Products of batch-mean Hermite polynomials, averaged over directions.
    h13 = m13 - 3 * mean_term
    h33 = m33 - 6 * m13 + 9 * mean_term
    extra = -(4 * SECOND_MOMENT_WEIGHT / 3) * h13 + (WEIGHT_T6 / 36) * h33
    if order == 3:
        return extra

    m2 = norm2.mean(-1) / k
    m4 = 3 * norm2.square().mean(-1) / d4
    m22 = second_term + 2 * m2 - 1
    m24 = ((3 * norm_product + 12 * dot2) * right_norm2).mean(pair) / d6
    d8 = d6 * (k + 6)
    m44 = (9 * norm_product.square() + 72 * norm_product * dot2 + 24 * dot2.square()).mean(pair) / d8
    h24 = m24 - 6 * m22 + 9 * m2 - m4 - 3
    h44 = m44 - 12 * m24 + 36 * m22 + 6 * m4 - 36 * m2 + 9
    return extra - (WEIGHT_T6 / 24) * h24 + (WEIGHT_T8 / 576) * h44


def regularizer(z: torch.Tensor, order: int = 2) -> torch.Tensor:
    """Score each (..., batch, features) batch independently and return the mean."""
    if order not in (2, 3, 4):
        raise ValueError("Expected DSR-V order 2, 3 or 4")
    if z.ndim < 2 or z.numel() == 0 or not z.is_floating_point():
        raise ValueError("Expected a nonempty floating-point tensor shaped (..., batch, features)")
    n, k = z.shape[-2:]
    with torch.autocast(device_type=z.device.type, enabled=False):
        if z.dtype in (torch.float16, torch.bfloat16):
            z = z.float()
        output_device, output_dtype = z.device, z.dtype
        if order > 2:
            # Raw moments nearly cancel when a batch matches the Gaussian target.
            if z.device.type == "mps":
                z = z.cpu()  # MPS does not support float64.
            z = z.double()
        mean = z.mean(dim=-2)
        second = (z.transpose(-1, -2) @ z) / n
        delta = second - torch.eye(k, device=z.device, dtype=z.dtype)
        trace = delta.diagonal(dim1=-2, dim2=-1).sum(-1)
        mean_term = mean.square().mean(-1)
        second_term = (trace.square() + 2 * delta.square().sum(dim=(-2, -1))) / (k * (k + 2))
        loss = MEAN_WEIGHT * mean_term + SECOND_MOMENT_WEIGHT * second_term
        if order > 2:
            loss = loss + _higher_order_terms(z, order, mean_term, second_term)
            loss = loss.clamp_min(0)  # The integrated square can round below zero.
        return (n * loss.mean()).to(output_dtype).to(output_device)
