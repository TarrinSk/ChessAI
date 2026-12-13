"""Export a trained network's weights as a flat float32 file + JSON manifest for the browser."""
import json, os, sys, torch
src, name = sys.argv[1], sys.argv[2]
sd = torch.load(src, map_location="cpu"); os.makedirs("models", exist_ok=True); off = 0; man = []
with open(f"models/{name}.bin", "wb") as fh:
    for k, v in sd.items():
        a = v.float().numpy().astype("<f4"); fh.write(a.tobytes()); man.append({"name": k, "shape": list(a.shape), "offset": off}); off += a.size
json.dump({"arch": "former", "d": 128, "layers": 4, "heads": 4, "tensors": man}, open(f"models/{name}.json", "w"))
print(name, off, "floats")
