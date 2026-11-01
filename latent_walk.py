import os
import subprocess
import time
import math
import torch
import cv2
from models import Generator, SRVGGNetCompact


# globals
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

RECORD = False
VIDEO_DURATION_SECONDS = 30
FPS = 60
OUTPUT_FILENAME = "exports/flower_space.mp4"

# =============================================================================================================
# GAN STUFF
# =============================================================================================================
latent_dim = 100
image_size = 128
weight_path = "models/generator_flowers128.pth"

model = Generator(latent_dim, image_size).to(device)
model.load_state_dict(torch.load(weight_path, map_location=device))
model.eval()

@torch.no_grad()
def render(z_vec):
    low_res = model(z_vec)                           
    low_res = (low_res * 0.5 + 0.5).clamp(0, 1)      

    neural_upscaled = upscaler(low_res)

    crisp_res = amd_rcas(neural_upscaled)

    image = (crisp_res.squeeze(0) * 255).to(torch.uint8)
    return image[[2, 1, 0]].permute(1, 2, 0).cpu().numpy()

# network bending
def bend_hook(module, input, output):
    # output[:, 0::2] = output[:, 1::2]
    output[:, 0::2] = torch.roll(output[:, 0::2], shifts=1, dims=1)
    output[:, 0::7] = torch.roll(output[:, 0::7], shifts=34, dims=1)
    # output = torch.roll(output, shifts=7, dims=1)
    
    return output

# =============================================================================================================
# UPSCALING STUFF
# =============================================================================================================

# neural upscaler
upscaler_weight_path = "models/realesr-general-x4v3.pth"
upscaler = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type='prelu').to(device)
weights = torch.load(upscaler_weight_path, map_location=device)
key = 'params_ema' if 'params_ema' in weights else ('params' if 'params' in weights else None)
upscaler.load_state_dict(weights[key] if key else weights, strict=True)
upscaler.eval()

# amd gradient upscale algo
def amd_rcas(img, sharpness=0.24):
    """
    AMD FidelityFX Robust Contrast-Adaptive Sharpening (RCAS).
    sharpness: 0.1 (subtle) to 0.5 (crisp/etched)
    Takes <0.3 ms on GPU.
    """
    upscaled = torch.nn.functional.interpolate(img, scale_factor=2, mode='bicubic', align_corners=False)
    
    padded = torch.nn.functional.pad(upscaled, (1, 1, 1, 1), mode='replicate')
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

# =============================================================================================================
# MAIN
# =============================================================================================================

def main():
    # window setup
    cv2.namedWindow("A Walk Through Flower Space", cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    if not RECORD:
        cv2.setWindowProperty("A Walk Through Flower Space", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # video writer setup
    writer = None
    total_frames = int(VIDEO_DURATION_SECONDS * FPS) if RECORD else None
    frame_count = 0

    if RECORD:
        output_dir = os.path.dirname(OUTPUT_FILENAME)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
        # 8x upscale
        output_res = (image_size * 8, image_size * 8)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(OUTPUT_FILENAME, fourcc, FPS, output_res)
        print(f"[RECORDING] Output will be saved to: {OUTPUT_FILENAME}")
        print(f"[RECORDING] Target: {total_frames} frames ({VIDEO_DURATION_SECONDS}s at {FPS} FPS)")

    # introduce network bends
    conv_layers = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    target_layer_1 = conv_layers[-2]
    target_layer_2 = conv_layers[-3]

    hook_handle_1 = target_layer_1.register_forward_hook(bend_hook)
    hook_handle_2 = target_layer_2.register_forward_hook(bend_hook)
    
    # random sphere flight params
    speed = 10.0
    perturb_rate = 10.0
    truncation = 0.85

    # initialize flight path
    R = math.sqrt(latent_dim) * truncation
    
    z = torch.randn(1, latent_dim, device=device)
    z = R * torch.nn.functional.normalize(z, dim=-1)

    v_raw = torch.randn(1, latent_dim, device=device)
    v_tangent = v_raw - (v_raw * z).sum() * (z / (R * R))
    v = speed * torch.nn.functional.normalize(v_tangent, dim=-1)

    last_time = time.time()
    
    try:
        while True:
            # get dt
            if RECORD:
                dt = 1.0 / FPS  # Constant step ensures perfectly smooth playback in exported video
            else:
                current_time = time.time()
                dt = current_time - last_time
                last_time = current_time
                dt = min(dt, 0.05)  # guards against random hangups

            # update position on sphere
            d_theta = (speed * dt) / R
            z_hat = z / R
            v_hat = v / speed

            z_new_hat = math.cos(d_theta) * z_hat + math.sin(d_theta) * v_hat
            z = R * torch.nn.functional.normalize(z_new_hat, dim=-1)

            # update velocity to sphere tangent space
            v_hat = -math.sin(d_theta) * z_hat + math.cos(d_theta) * v_hat

            # perturb velocity
            noise = torch.randn(1, latent_dim, device=device)
            noise_tangent = noise - (noise * z_new_hat).sum() * z_new_hat
            noise_hat = torch.nn.functional.normalize(noise_tangent, dim=-1)

            theta_perturbed = perturb_rate * dt
            v_pertrubed_hat = math.cos(theta_perturbed) * v_hat + math.sin(theta_perturbed) * noise_hat

            v = speed * torch.nn.functional.normalize(v_pertrubed_hat, dim=-1)
            
            # get rendered frame
            frame = render(z)

            # record frame
            if RECORD:
                writer.write(frame)
                frame_count += 1
                percent = (frame_count / total_frames) * 100
                print(f"\rRecording: {frame_count}/{total_frames} frames ({percent:.1f}%)", end="")
                
                if frame_count >= total_frames:
                    print("\nRecording complete! Re-encoding...")
                    break

            # display frame
            cv2.imshow("A Walk Through Flower Space", frame)

            # escape
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                break
    finally:
        hook_handle_1.remove()
        hook_handle_2.remove()
        if writer is not None:
            writer.release()
            cv2.destroyAllWindows()
            
            # re-encode to h264
            temp_file = OUTPUT_FILENAME.replace(".mp4", "_raw.mp4")
            os.replace(OUTPUT_FILENAME, temp_file)
            
            print("[INFO] Converting to universally compatible H.264...")
            cmd = [
                "ffmpeg", "-y",
                "-i", temp_file,
                "-c:v", "libx264",
                "-crf", "18",
                "-preset", "fast",
                "-pix_fmt", "yuv420p",
                OUTPUT_FILENAME
            ]
            subprocess.run(cmd, check=True)
            os.remove(temp_file)
            print(f"[DONE] Saved final H.264 video to: {OUTPUT_FILENAME}")
    
if __name__ == '__main__':
    main()
