import torch, numpy as np, sys
sd = torch.load(sys.argv[1])
np.savez(sys.argv[2], **{k: v.numpy().astype(np.float32) for k, v in sd.items()})
print('exported', len(sd), 'tensors', sum(v.numel() for v in sd.values()), 'params')
