import torch
import torch.nn.functional as F
import numpy as np
import cv2

def amd_rcas(img: torch.Tensor, sharpness: float) -> torch.Tensor:
    """
    AMD FidelityFX Robust Contrast-Adaptive Sharpening (RCAS).
    sharpness: 0.1 (subtle) to 0.5 (crisp/etched)
    Takes <0.3 ms on GPU.
    """
    upscaled = F.interpolate(img, scale_factor=2, mode='bicubic', align_corners=False)
    
    padded = F.pad(upscaled, (1, 1, 1, 1), mode='replicate')
    b = padded[:, :, :-2, 1:-1]   # North
    d = padded[:, :, 1:-1, :-2]   # West
    e = padded[:, :, 1:-1, 1:-1]   # Center
    f = padded[:, :, 1:-1, 2:]    # East
    h = padded[:, :, 2:, 1:-1]    # South

    # Local min/max contrast adaptation
    min_rgb = torch.minimum(torch.minimum(torch.minimum(b, d), torch.minimum(f, h)), e)
    max_rgb = torch.maximum(torch.maximum(torch.maximum(b, d), torch.maximum(f, h)), e)

    # Adaptive non-ringing weight
    amp = torch.sqrt(torch.clamp(torch.minimum(min_rgb, 1.0 - max_rgb) / (max_rgb + 1e-5), 0.0, 1.0))
    w = amp * (-sharpness)

    # Filtered output: E' = (w*(B+D+F+H) + E) / (4*w + 1)
    return ((w * (b + d + f + h) + e) / (4.0 * w + 1.0)).clamp(0.0, 1.0)

@torch.no_grad()
def gamma_dimming(
    tensor: torch.Tensor,
    energy: float,
    max_gamma: float = 2.6,
    max_black_crush: float = 0.08
) -> torch.Tensor:
    energy = float(max(0.0, min(1.0, energy)))
    if energy >= 0.99:
        return tensor

    lack_of_sub = 1.0 - energy

    # 1. Subtract a subtle black-point floor so near-blacks clip to pure 0.0
    black_point = max_black_crush * lack_of_sub
    if black_point > 0.0:
        tensor = (tensor - black_point).clamp_(0.0, 1.0) / (1.0 - black_point)

    # 2. Apply gamma curve > 1.0 to pull darks/low-mids down while keeping whites bright
    gamma = 1.0 + (max_gamma - 1.0) * lack_of_sub
    return tensor.pow_(gamma)

@torch.no_grad()
def render_frame(gan: torch.nn.Module, z: torch.Tensor, upscaler: torch.nn.Module, rcas_sharpness: float = 0.24, energy: float = 1.0) -> np.ndarray:
    """Samples GAN, performs neural upscaling, and RCAS upscaling. Returns BGR array"""
    low_res = gan(z)
    low_res = (low_res * 0.5 + 0.5).clamp(0, 1)

    neural_upscaled = upscaler(low_res)
    crisp_res = amd_rcas(neural_upscaled, rcas_sharpness)

    gamma_adjusted = gamma_dimming(crisp_res, energy)

    image = (gamma_adjusted.squeeze(0) * 255).to(torch.uint8)
    return image[[2, 1, 0]].permute(1, 2, 0).cpu().numpy()

def get_canvas_from_frame(frame: np.ndarray, target_resolution: tuple[int, int]) -> np.ndarray:
    """Centers square frame on black background"""
    w, h = target_resolution[0], target_resolution[1]
    side = min(w, h)

    scaled = cv2.resize(frame, (side, side), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    y_offset = (h - side) // 2
    x_offset = (w - side) // 2
    canvas[y_offset : y_offset + side, x_offset : x_offset + side] = scaled

    return canvas
