
import h5py
import numpy as np
import os
import sys

# Add project root to path to allow imports if needed, 
# though we'll just implement the metric directly for simplicity.
sys.path.append(os.getcwd())

def central_divergence(u, v, dx=0.00125, dy=0.00125):
    """Computes divergence using central differences."""
    # u, v shape: (H, W)
    if u.shape[0] < 3 or u.shape[1] < 3:
        return np.zeros_like(u) # Too small

    # Central difference
    # du/dx at (y, x) approx (u(y, x+1) - u(y, x-1)) / 2dx
    du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx)
    dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * dy)
    
    return du_dx + dv_dy

def analyze_h5_divergence(file_path, num_samples=100):
    print(f"Analyzing {file_path}...")
    try:
        with h5py.File(file_path, 'r') as f:
            # key is 'data' based on yaml
            if 'data' not in f:
                print(f"Key 'data' not found. Keys: {list(f.keys())}")
                return

            ds = f['data']
            total_frames = ds.shape[0]
            print(f"Total frames: {total_frames}, Shape: {ds.shape}")
            
            # Assuming shape is (N, C, H, W) or (N, H, W, C)
            # The yaml says: gt_channels: [0, 1] # u, v
            # Let's inspect shape
            sample = ds[0]
            print(f"Sample shape: {sample.shape}")
            
            # Heuristic for channel dim
            if sample.shape[0] <= 3: # (C, H, W)
                u_idx, v_idx = 0, 1
                is_channel_first = True
            else: # (H, W, C)
                u_idx, v_idx = 0, 1
                is_channel_first = False
                
            divergences = []
            magnitudes = []
            
            indices = np.linspace(0, total_frames-1, num_samples, dtype=int)
            
            for i in indices:
                frame = ds[i]
                if is_channel_first:
                    u = frame[u_idx]
                    v = frame[v_idx]
                else:
                    u = frame[..., u_idx]
                    v = frame[..., v_idx]
                
                div = central_divergence(u, v)
                divergences.append(np.mean(np.abs(div)))
                magnitudes.append(np.mean(np.sqrt(u**2 + v**2)))
            
            avg_abs_div = np.mean(divergences)
            avg_mag = np.mean(magnitudes)
            
            print(f"Average Mean Absolute Divergence: {avg_abs_div:.6f}")
            print(f"Average Velocity Magnitude: {avg_mag:.6f}")
            print(f"Ratio (Div/Mag): {avg_abs_div/avg_mag:.6f}")
            
            if avg_abs_div > 1.0: # Arbitrary threshold, but expected to be near 0 for incompressible
                print("\nCONCLUSION: The GT data has SIGNIFICANT divergence.")
            else:
                print("\nCONCLUSION: The GT data has low divergence.")

    except Exception as e:
        print(f"Error reading H5: {e}")

if __name__ == "__main__":
    analyze_h5_divergence('datasets/data1_chao.h5')
