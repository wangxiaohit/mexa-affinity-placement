# One-off: read the repo GCN state_dict with torch and store it as numpy arrays.
import sys, numpy as np, torch
torch.set_num_threads(1)
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
arrs = {k: v.detach().cpu().numpy() for k, v in sd.items()}
for k, v in arrs.items(): print(k, v.shape, v.dtype)
np.savez(sys.argv[2], **arrs)
