# used to check if the unsharded file can be read by pythons safetensor parser

from safetensors import safe_open

path = "unsharded/name.safetensors"

with safe_open(path, framework="pt", device="cpu") as f:
    keys = f.keys()

    print(f"Found {len(keys)} tensors")

    for name in keys:
        tensor_slice = f.get_slice(name)
        print(f"{name}: {tensor_slice.get_shape()}")

print("Safetensors file successfully opened!")