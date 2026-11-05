import os
import subprocess
import time
import torch
import cv2
import numpy as np

from latent_walk import upscaler_weight_path
from models import Generator, SRVGGNetCompact
from walk import HypersphereWalker
from visuals import render_frame, get_canvas_from_frame
from bending import NetworkBender
from audio import AudioReactor

# ================================================================
# CONFIGURATION MACROS
# ================================================================
RECORD = False
VIDEO_DURATION_SECONDS = 20
FPS = 60
OUTPUT_FILENAME = "exports/flower_space.mp4"
# ================================================================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # generator parameters
    latent_dim = 100
    image_size = 128
    gan_weight_path = "models/generator_flowers128.pth"

    # initialize generator
    model = Generator(latent_dim, image_size).to(device)
    model.load_state_dict(torch.load(gan_weight_path, map_location=device))
    model.eval()

    # initialize upscaler
    upscaler_weight_path = "models/realesr-general-x4v3.pth"
    upscaler = SRVGGNetCompact(num_in_ch=3,
                               num_out_ch=3,
                               num_feat=64,
                               num_conv=32,
                               upscale=4,
                               act_type='prelu').to(device)
    upscaler_weights = torch.load(upscaler_weight_path, map_location=device)
    key = 'params_ema' if 'params_ema' in upscaler_weights else ('params' if 'params' in upscaler_weights else None)
    upscaler.load_state_dict(upscaler_weights[key] if key else upscaler_weights, strict=True)
    upscaler.eval()

    #initialize other systems
    walker = HypersphereWalker(dimension=latent_dim,
                               speed=10.0,
                               perturb=10.0,
                               truncation=0.85,
                               device=device)
    bender_1 = NetworkBender(model, target_layer_idx=2, stride=3, shift=2)
    bender_2 = NetworkBender(model, target_layer_idx=4, stride=3, shift=2)
    audio = AudioReactor().start()

    # Set up window and recording
    window_name = "A Walk Through Flower Space " + ("(RECORDING..)" if RECORD else "")
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    if not RECORD:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_ASPECT_RATIO, cv2.WINDOW_FREERATIO)

    writer = None
    frame_count = 0
    total_frames = int(FPS * VIDEO_DURATION_SECONDS) if RECORD else 0

    if RECORD:
        output_dir = os.path.dirname(OUTPUT_FILENAME)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
        output_res = (image_size * 8, image_size * 8)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(OUTPUT_FILENAME, fourcc, FPS, output_res)
        print(f"[RECORDING] Output will be saved to: {OUTPUT_FILENAME}")
        print(f"[RECORDING] Target: {total_frames} frames ({VIDEO_DURATION_SECONDS}s at {FPS} FPS)")

    last_time = time.time()

    # main loop
    try:
        while True:
            # get dt
            if RECORD:
                dt = 1.0 / FPS
            else:
                current_time = time.time()
                dt = current_time - last_time
                last_time = current_time
                dt = min(dt, 0.05)  # guards against random hangups

            #update audio state
            audio.update(dt)
            walker.speed = 5.0 + 50.0 * audio.kick_env
            walker.perturb = 10.0 + 10.0 * audio.kick_env
            energy = np.sqrt(audio.bands['sub'] * audio.bands['high'])
            
            # update position on hypersphere and create frame
            z = walker.step(dt)
            frame = render_frame(model, z, upscaler, energy=audio.bands['sub'])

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
            rect = cv2.getWindowImageRect(window_name)
            canvas = get_canvas_from_frame(frame, target_resolution=(rect[2], rect[3]))
            cv2.imshow(window_name, canvas)

            #handle input
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                break
    finally:
        audio.stop()
        bender_1.remove()
        bender_2.remove()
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
