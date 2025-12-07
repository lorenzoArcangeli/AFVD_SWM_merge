import os
import sys
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import subprocess
import random
import gc
from PIL import Image
from tqdm import tqdm

# ==============================================================================
# 0. CONFIGURATION
# ==============================================================================

# SETTINGS TO FIX OOM
VAE_CHUNK_SIZE = 2      # Reduced from 8 to 2. Slower, but fits in VRAM.
MAX_RESOLUTION = 768    # Downscale if video is larger than this (maintain aspect ratio)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_ROOT = os.path.join(PROJECT_ROOT, "dataset", "clips_original", "custom_data")
OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "dataset", "CustomGen", "reconstructed")

PYRAMID_FLOW_REPO_PATH = os.path.join(SCRIPT_DIR, "Pyramid-Flow")
VAE_CHECKPOINT_PATH = os.path.join(SCRIPT_DIR, "pyramid-flow-sd3", "causal_video_vae")

# Set allocator config to reduce fragmentation (Solution 1 from error message)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

print(f"--- CONFIG ---")
print(f"Chunk Size:      {VAE_CHUNK_SIZE}")
print(f"Max Resolution:  {MAX_RESOLUTION}px")
print(f"Input Data:      {INPUT_ROOT}")
print(f"----------------")

# ==============================================================================
# 1. VAE WRAPPER (Optimized)
# ==============================================================================
class PyramidFlowVAEWrapper(nn.Module):
    def __init__(self, device='cuda', use_fp16=True):
        super().__init__()
        self.device = device
        self.use_fp16 = use_fp16

        if PYRAMID_FLOW_REPO_PATH not in sys.path:
            sys.path.insert(0, PYRAMID_FLOW_REPO_PATH)

        try:
            from video_vae import CausalVideoVAE
        except ImportError as e:
            print(f"[CRITICAL] Import failed: {e}")
            sys.exit(1)

        print(f"Loading VAE weights...")
        self.vae = CausalVideoVAE.from_pretrained(VAE_CHECKPOINT_PATH)

        if use_fp16:
            self.vae = self.vae.half()

        self.vae.to(device)
        self.vae.eval()

    def forward(self, x):
        B, C, T, H, W = x.shape
        x_in = (x * 2.0) - 1.0
        if self.use_fp16: 
            x_in = x_in.half()
        
        # USE THE GLOBAL CHUNK SIZE
        chunk_size = VAE_CHUNK_SIZE 
        decoded_chunks = []
        
        # Aggressive Clear before starting
        gc.collect()
        torch.cuda.empty_cache()
        
        for i in range(0, T, chunk_size):
            end_idx = min(i + chunk_size, T)
            x_chunk = x_in[:, :, i:end_idx, :, :]
            actual_frames = x_chunk.shape[2]
            
            # Padding logic
            pad_t = 0
            if actual_frames < chunk_size and actual_frames > 1:
                pad_t = chunk_size - actual_frames
                last_frame = x_chunk[:, :, -1:, :, :]
                padding = last_frame.repeat(1, 1, pad_t, 1, 1)
                x_chunk = torch.cat([x_chunk, padding], dim=2)
            
            try:
                with torch.no_grad():
                    posterior = self.vae.encode(x_chunk)
                    if hasattr(posterior, 'latent_dist'):
                        latents = posterior.latent_dist.sample()
                    elif hasattr(posterior, 'sample'):
                        latents = posterior.sample()
                    else:
                        latents = posterior
                        
                    decoded_chunk = self.vae.decode(latents)
                    if hasattr(decoded_chunk, 'sample'):
                        decoded_chunk = decoded_chunk.sample
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f" [!] OOM inside VAE chunk. Try reducing VAE_CHUNK_SIZE (Current: {VAE_CHUNK_SIZE})")
                    raise e
                raise e
            
            # Remove padding
            if pad_t > 0:
                decoded_chunk = decoded_chunk[:, :, :actual_frames, :, :]

            decoded_chunks.append(decoded_chunk.float())
            
            # AGGRESSIVE CLEANUP PER CHUNK
            del x_chunk, posterior, latents, decoded_chunk
            torch.cuda.empty_cache()
            
        x_out = torch.cat(decoded_chunks, dim=2)
        x_out = (x_out + 1.0) / 2.0
        
        # Resize output if VAE shifted dimensions slightly
        _, _, T_out, H_out, W_out = x_out.shape
        if T_out != T or H_out != H or W_out != W:
            x_out = F.interpolate(
                x_out, size=(T, H, W), mode='trilinear', align_corners=False
            )
        
        return torch.clamp(x_out, 0.0, 1.0)

# ==============================================================================
# 2. COMPRESSION
# ==============================================================================
def strict_compression_simulation(video_tensor, temp_path="temp_rec.mp4"):
    B, T, C, H, W = video_tensor.shape
    
    video_np = video_tensor.squeeze(0).permute(0, 2, 3, 1).cpu().numpy() 
    video_np = (video_np * 255).astype(np.uint8)

    intermediate_path = "raw_temp.avi"
    out = cv2.VideoWriter(intermediate_path, cv2.VideoWriter_fourcc(*'FFV1'), 30.0, (W, H))
    if not out.isOpened():
         out = cv2.VideoWriter(intermediate_path, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (W, H))
         
    for frame in video_np:
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    out.release()

    crf_value = random.randint(16, 30)
    ffmpeg_cmd = [
        'ffmpeg', '-y', '-v', 'error',
        '-i', intermediate_path,
        '-c:v', 'libx264', '-profile:v', 'main', '-level', '3.1',
        '-crf', str(crf_value), '-pix_fmt', 'yuv420p',
        temp_path
    ]
    try:
        subprocess.run(ffmpeg_cmd, check=True)
    except subprocess.CalledProcessError:
        pass

    if not os.path.exists(temp_path):
        return video_tensor 
        
    cap = cv2.VideoCapture(temp_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if frame.shape[:2] != (H, W):
            frame = cv2.resize(frame, (W, H))
        frames.append(frame)
    cap.release()

    if os.path.exists(intermediate_path): os.remove(intermediate_path)
    if os.path.exists(temp_path): os.remove(temp_path)

    if len(frames) == 0: return video_tensor 
    while len(frames) < T: frames.append(frames[-1])
    frames = frames[:T]
    
    processed_np = np.stack(frames)
    tensor = torch.from_numpy(processed_np).float() / 255.0
    return tensor.permute(0, 3, 1, 2).unsqueeze(0)

# ==============================================================================
# 3. MAIN LOOP
# ==============================================================================
def process_dataset():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("Initializing VAE...")
    vae = PyramidFlowVAEWrapper(device=device, use_fp16=True)
    
    if not os.path.exists(INPUT_ROOT):
        print(f"Error: Input directory not found: {INPUT_ROOT}")
        return

    video_folders = sorted(glob.glob(os.path.join(INPUT_ROOT, "*")))
    print(f"Scanning {len(video_folders)} folders in {INPUT_ROOT}...")
    
    for video_folder in tqdm(video_folders):
        folder_name = os.path.basename(video_folder)
        
        # Paths
        if "real" in folder_name:
            recon_name = folder_name.replace("real", "recon")
        else:
            recon_name = f"recon_{folder_name}"
        output_dir = os.path.join(OUTPUT_ROOT, recon_name)

        # Skip Logic
        frame_paths = sorted(glob.glob(os.path.join(video_folder, "*.png")))
        if not frame_paths: 
            # print(f"Skipping {folder_name}: No frames found")
            continue
        num_input_frames = len(frame_paths)

        if os.path.exists(output_dir):
            existing_frames = glob.glob(os.path.join(output_dir, "*.png"))
            if len(existing_frames) >= num_input_frames - 1:
                # Uncomment if you want to see skips
                # print(f"Skipping {folder_name}: Already processed ({len(existing_frames)} frames)")
                continue
            else:
                print(f"Resuming {folder_name}: Found {len(existing_frames)}/{num_input_frames} frames (Incomplete)")
            
        os.makedirs(output_dir, exist_ok=True)
        
        # Load & Resize Images (SAFETY RESIZE)
        frames = []
        try:
            for p in frame_paths:
                img = Image.open(p).convert("RGB")
                w, h = img.size
                
                # Logic: Scale down if too big, maintain aspect ratio, align to 8
                scale = 1.0
                if max(w, h) > MAX_RESOLUTION:
                    scale = MAX_RESOLUTION / max(w, h)
                    
                new_w = int(w * scale)
                new_h = int(h * scale)
                
                # Ensure div by 8
                new_w -= new_w % 8
                new_h -= new_h % 8
                
                if new_w != w or new_h != h:
                    img = img.resize((new_w, new_h), Image.LANCZOS)
                    
                frames.append(np.array(img))
        except Exception as e:
            print(f"Error reading frames for {folder_name}: {e}")
            continue
            
        if not frames: continue
        
        # Log Start
        # print(f"Processing {folder_name}: {len(frames)} frames @ {new_w}x{new_h}")
        
        video_np = np.stack(frames)
        video_tensor = torch.from_numpy(video_np).float() / 255.0
        video_tensor = video_tensor.permute(3, 0, 1, 2).unsqueeze(0).to(device)
        
        try:
            recon = vae(video_tensor) 
            recon = recon.permute(0, 2, 1, 3, 4)
            
            # Compression happens on CPU
            # Clear GPU memory before CPU-heavy task to be safe
            torch.cuda.empty_cache() 
            compressed = strict_compression_simulation(recon)
            
            compressed_np = (compressed.squeeze(0).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            
            for i, frame in enumerate(compressed_np):
                if i < len(frame_paths):
                    fname = os.path.basename(frame_paths[i])
                    Image.fromarray(frame).save(os.path.join(output_dir, fname))
                    
            # print(f"Success: {folder_name}")
                    
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"\n[FAIL] OOM on {folder_name}. Input size was {new_w}x{new_h}, {len(frames)} frames.")
                print("Skipping this video.")
                torch.cuda.empty_cache()
                continue
            else:
                print(f"Error on {folder_name}: {e}")
                continue
        except Exception as e:
            print(f"Error on {folder_name}: {e}")
            continue

if __name__ == "__main__":
    process_dataset()