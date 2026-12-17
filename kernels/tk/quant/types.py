# Extracted from deepseek-ai/TileKernels 370fc7fcc09a: tile_kernels/quant/types.py. Local imports adapted.
import torch

QuantTensor = tuple[torch.Tensor, torch.Tensor]
