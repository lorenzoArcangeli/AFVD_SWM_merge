import os
import glob
import torch
import random
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, default_collate
from torchvision.transforms import v2 as Tv2
from torchvision.transforms.v2 import functional as F_v2
from swm_utils import HaarWavelet2D, apply_waverep

class Video_dataset(Dataset):
    def __init__(self, opt, root):
        super().__init__()
        
        # ======================================================================
        # CONFIGURATION
        # ======================================================================
        self.size = 224
        self.n_frames = opt.n_frames
        self.num_batches = opt.num_batches
        self.dilation = opt.dilation
        self.augment = (opt.split == 'train')
        
        # Normalization (CLIP/DINOv2 standard stats)
        self.norm_mean = [0.48145466, 0.4578275, 0.40821073]
        self.norm_std = [0.26862954, 0.26130258, 0.27577711]
        
        self.final_transform = Tv2.Compose([
            Tv2.Normalize(mean=self.norm_mean, std=self.norm_std)
        ])

        # ======================================================================
        # SWM: SEEING WHAT MATTERS SETUP
        # ======================================================================
        self.wavelet_processor = HaarWavelet2D()
        self.waverep_prob = 0.50 
        
        # Paths for Aligned Pairs
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir) # AFVD_SWM/
        
        self.real_root_lookup = os.path.join(project_root, 'dataset', 'clips_original', 'custom_data')
        self.recon_root_lookup = os.path.join(project_root, 'dataset', 'CustomGen', 'reconstructed')

        # ======================================================================
        # DATA LOADING
        # ======================================================================
        self.samples = []
        
        if not os.path.exists(root):
            print(f"[Warning] Root not found: {root}")
        else:
            video_folders = sorted(os.listdir(root))
            
            # Filter logic
            valid_videos = None
            if opt.split and os.path.exists(f'split/{opt.split}.txt'):
                with open(f'split/{opt.split}.txt') as f:
                    valid_videos = set([line.strip() for line in f.readlines()])

            for folder in video_folders:
                if valid_videos is not None and folder not in valid_videos:
                    continue
                    
                dir_path = os.path.join(root, folder)
                if not os.path.isdir(dir_path): continue
                
                # Check for frames
                frames = sorted(glob.glob(os.path.join(dir_path, '*.png')))
                
                # Original Limit Logic
                limit = 105 if 'clips_original' in root else 1000
                frames = frames[:limit]
                
                if len(frames) < self.n_frames: continue 

                # Determine Label
                is_real = 'clips_original' in root or 'real' in folder
                target = 0.0 if is_real else 1.0
                if opt.invert_labels: target = 1.0 - target

                # Add Sample
                self.samples.append({
                    'paths': frames,
                    'target': target,
                    'video_name': folder,
                    'is_fake': not is_real
                })
                
                # Class Balancing (Double Sample Real)
                if opt.split == 'train' and is_real:
                    self.samples.append({
                        'paths': frames,
                        'target': target,
                        'video_name': folder,
                        'is_fake': not is_real
                    })

    def _get_aligned_swm_pair(self, video_name):
        try: vid_id = video_name.split('_')[-1]
        except: return None, None

        real_dir = os.path.join(self.real_root_lookup, f"real_{vid_id}")
        recon_dir = os.path.join(self.recon_root_lookup, f"recon_{vid_id}")

        if os.path.exists(real_dir) and os.path.exists(recon_dir):
            real_paths = sorted(glob.glob(os.path.join(real_dir, '*.png')))
            recon_paths = sorted(glob.glob(os.path.join(recon_dir, '*.png')))
            
            if len(real_paths) > 0 and len(recon_paths) > 0:
                return real_paths, recon_paths
        return None, None

    def load_clip_tensor(self, paths, indices):
        tensors = []
        for idx in indices:
            safe_idx = min(idx, len(paths) - 1)
            img = Image.open(paths[safe_idx]).convert("RGB")
            img_tensor = F_v2.to_dtype(F_v2.to_image(img), torch.float32, scale=True)
            tensors.append(img_tensor)
        return torch.stack(tensors).permute(1, 0, 2, 3)

    def _pad_to_divisor(self, t, divisor=8):
        h, w = t.shape[-2:]
        pad_h = (divisor - h % divisor) % divisor
        pad_w = (divisor - w % divisor) % divisor
        if pad_h > 0 or pad_w > 0:
            return torch.nn.functional.pad(t, (0, pad_w, 0, pad_h), mode='reflect')
        return t

    def __len__(self):
        return len(self.samples)

    def _get_one_sample(self, index):
        """
        Internal helper to generate ONE augmented clip from the video at `index`.
        """
        sample = self.samples[index]
        
        # 1. Temporal Sampling
        total_frames = len(sample['paths'])
        required_span = (self.n_frames - 1) * self.dilation + 1
        
        if self.augment:
            start_frame = random.randint(0, max(0, total_frames - required_span))
        else:
            start_frame = max(0, (total_frames - required_span) // 2)
        indices = [start_frame + i * self.dilation for i in range(self.n_frames)]

        # 2. SWM Logic
        apply_swm = False
        swm_real, swm_recon = None, None

        if self.augment and sample['is_fake'] and random.random() < self.waverep_prob:
            real_p, recon_p = self._get_aligned_swm_pair(sample['video_name'])
            if real_p and recon_p:
                apply_swm = True
                swm_start = random.randint(0, max(0, len(real_p) - required_span))
                swm_idx = [swm_start + i * self.dilation for i in range(self.n_frames)]
                swm_real = self.load_clip_tensor(real_p, swm_idx)
                swm_recon = self.load_clip_tensor(recon_p, swm_idx)
                
                # Fix dimensions if Recon was downscaled
                if swm_real.shape[-2:] != swm_recon.shape[-2:]:
                    swm_real = F_v2.resize(swm_real, size=swm_recon.shape[-2:], 
                                         interpolation=Tv2.InterpolationMode.BILINEAR, antialias=True)

        if not apply_swm:
            main_clip = self.load_clip_tensor(sample['paths'], indices)

        # 3. Synchronized Spatial Transforms
        if self.augment:
            ref = swm_real if apply_swm else main_clip
            i, j, h, w = Tv2.RandomResizedCrop.get_params(ref, scale=(0.8, 1.0), ratio=(0.75, 1.33))
            do_h = random.random() < 0.5
            do_v = random.random() < 0.5
            
            def transform(c):
                c = F_v2.resized_crop(c, i, j, h, w, (self.size, self.size))
                if do_h: c = F_v2.horizontal_flip(c)
                if do_v: c = F_v2.vertical_flip(c)
                return c

            if apply_swm:
                swm_real = transform(swm_real)
                swm_recon = transform(swm_recon)
            else:
                main_clip = transform(main_clip)
        else:
            if not apply_swm: main_clip = F_v2.resize(main_clip, (self.size, self.size))

        # 4. WaveRep
        final_clip = None
        if apply_swm:
            try:
                real_in = self._pad_to_divisor(swm_real).permute(1,0,2,3).reshape(-1, 3, swm_real.shape[2], swm_real.shape[3])
                fake_in = self._pad_to_divisor(swm_recon).permute(1,0,2,3).reshape(-1, 3, swm_recon.shape[2], swm_recon.shape[3])
                
                rnd = random.random()
                mode = 'full' if rnd < 0.6 else ('horizontal' if rnd < 0.8 else 'base')
                
                aug = apply_waverep(real_in, fake_in, self.wavelet_processor, mode=mode)
                final_clip = aug.view(self.n_frames, 3, aug.shape[2], aug.shape[3]).permute(1,0,2,3)[..., :self.size, :self.size]
            except:
                final_clip = swm_recon[..., :self.size, :self.size]
        else:
            final_clip = main_clip

        # 5. Visual Augmentations (Fixes included: Permute for JPEG)
        if self.augment and random.random() < 0.3:
            if random.random() < 0.5:
                # Spatial Blur
                sigma = random.uniform(0, 3)
                final_clip = F_v2.gaussian_blur(final_clip, kernel_size=15, sigma=sigma)
            else:
                # JPEG - Needs (Time, Channels, H, W)
                final_clip_u8 = (final_clip * 255).to(torch.uint8)
                final_clip_u8 = final_clip_u8.permute(1, 0, 2, 3)
                final_clip_u8 = F_v2.jpeg(final_clip_u8, quality=random.randint(65, 95))
                final_clip_u8 = final_clip_u8.permute(1, 0, 2, 3)
                final_clip = final_clip_u8.to(torch.float32) / 255.0

        # Temporal Blur
        if self.augment and random.random() < 0.2:
            temporal_view = final_clip.permute(0, 2, 3, 1) # C, H, W, T
            temporal_view = F_v2.gaussian_blur(temporal_view, kernel_size=(1, 3))
            final_clip = temporal_view.permute(0, 3, 1, 2)

        # 6. Final Format (Normalize expects Batch/Time as dim 0)
        final_clip = final_clip.permute(1, 0, 2, 3) # (C, T, H, W) -> (T, C, H, W)
        final_clip = self.final_transform(final_clip)
        final_clip = final_clip.permute(1, 0, 2, 3) # -> Back to (C, T, H, W)

        return final_clip, sample['target'], sample['video_name']

    def __getitem__(self, index):
        # Handle the Num_Batches loop here to satisfy collate_fn
        if self.num_batches == 1:
            return self._get_one_sample(index)
        else:
            samples = []
            for _ in range(self.num_batches):
                samples.append(self._get_one_sample(index))
            return samples

def create_dataloader(opt, subdir='.', is_train=True):
    roots = []
    if subdir == "train":
        opt.split = 'train'
        opt.batch_size = max(1, opt.batch_size // opt.num_batches)
        roots.append(os.path.join(opt.data_root, 'CustomGen', 'custom_data_gen'))
        roots.append(os.path.join(opt.data_root, 'clips_original', 'custom_data'))
    elif subdir == "val":
        opt.split = 'val'
        opt.batch_size = max(1, opt.batch_size // opt.num_batches)
        roots.append(os.path.join(opt.data_root, 'CustomGen', 'custom_data_gen'))
        roots.append(os.path.join(opt.data_root, 'clips_original', 'custom_data'))
    elif subdir == "test":
        opt.split = 'test'
        opt.batch_size = max(1, opt.batch_size // opt.num_batches)
        roots.append(os.path.join(opt.data_root, 'CustomGen', 'custom_data_gen'))
        roots.append(os.path.join(opt.data_root, 'clips_original', 'custom_data'))

    dset_lst = []
    for root in roots:
        if os.path.exists(root):
            dset_lst.append(Video_dataset(opt, root))
    
    if subdir == "test" and hasattr(opt, 'data_root_commercial'):
        # Benchmark loading logic if needed...
        pass

    if not dset_lst:
        raise ValueError("No valid datasets found!")

    dataset = torch.utils.data.ConcatDataset(dset_lst)
    return torch.utils.data.DataLoader(
        dataset, 
        batch_size=opt.batch_size, 
        num_workers=int(opt.num_threads),
        shuffle=is_train, 
        collate_fn=(lambda x: default_collate([p for v in x for p in v])) if opt.num_batches > 1 else None
    )