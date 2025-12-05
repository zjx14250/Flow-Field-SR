
import h5py
import numpy as np
import torch
import os

def project_div_free_fft(u, v):
    """
    Projects the 2D vector field (u, v) onto the divergence-free space 
    using FFT (assuming periodic boundaries).
    
    u, v: (H, W) numpy arrays or torch tensors
    """
    is_numpy = False
    if isinstance(u, np.ndarray):
        is_numpy = True
        u = torch.from_numpy(u)
        v = torch.from_numpy(v)
    
    H, W = u.shape
    device = u.device
    
    # Fourier Transform
    # rfft2 for real input
    u_hat = torch.fft.rfft2(u) # (H, W//2 + 1)
    v_hat = torch.fft.rfft2(v)
    
    # Frequencies
    kx = torch.fft.rfftfreq(W, d=1.0, device=device) # (W//2 + 1,)
    ky = torch.fft.fftfreq(H, d=1.0, device=device)  # (H,)
    
    # Meshgrid of wave vectors
    # kx varies along last dim, ky along first
    ky_grid, kx_grid = torch.meshgrid(ky, kx, indexing='ij')
    
    # Normalize k squared
    k2 = kx_grid**2 + ky_grid**2
    k2[0, 0] = 1.0 # Avoid division by zero at DC component (mean flow is preserved)
    
    # Projection: v_hat_divfree = v_hat - k * (k . v_hat) / |k|^2
    # dot product in fourier domain: kx * u_hat + ky * v_hat (divergence)
    div_hat = kx_grid * u_hat + ky_grid * v_hat
    
    # Correction
    u_hat_corr = kx_grid * div_hat / k2
    v_hat_corr = ky_grid * div_hat / k2
    
    u_hat_new = u_hat - u_hat_corr
    v_hat_new = v_hat - v_hat_corr
    
    # Inverse FFT
    u_new = torch.fft.irfft2(u_hat_new, s=(H, W))
    v_new = torch.fft.irfft2(v_hat_new, s=(H, W))
    
    if is_numpy:
        return u_new.numpy(), v_new.numpy()
    return u_new, v_new

def preprocess_dataset(src_path, dst_path):
    print(f"Processing {src_path} -> {dst_path} ...")
    
    try:
        with h5py.File(src_path, 'r') as f_src:
            if 'data' not in f_src:
                print("Error: 'data' key not found.")
                return
            
            data_src = f_src['data']
            shape = data_src.shape # (N, H, W, C) usually based on previous check
            
            # Determine layout
            # Previous check: Sample shape: (80, 200, 3) -> (H, W, C)
            # But let's handle both
            N = shape[0]
            
            with h5py.File(dst_path, 'w') as f_dst:
                # Create dataset
                ds_dst = f_dst.create_dataset('data', shape=shape, dtype=data_src.dtype)
                
                # Process in batches or one by one
                for i in range(N):
                    if i % 100 == 0:
                        print(f"Processing frame {i}/{N}...")
                        
                    frame = data_src[i] # (H, W, C)
                    
                    # Assume (H, W, C) layout from previous analysis
                    u = frame[..., 0]
                    v = frame[..., 1]
                    
                    # Project
                    u_clean, v_clean = project_div_free_fft(u, v)
                    
                    # Reconstruct
                    frame_clean = frame.copy()
                    frame_clean[..., 0] = u_clean
                    frame_clean[..., 1] = v_clean
                    
                    ds_dst[i] = frame_clean
                    
        print("Done.")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    src = 'datasets/data1_chao.h5'
    dst = 'datasets/data1_chao_divfree.h5'
    
    if os.path.exists(src):
        preprocess_dataset(src, dst)
    else:
        print(f"Source file {src} does not exist.")
