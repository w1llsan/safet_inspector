# Safetensors Inspector

A Rust library for inspecting, validating, and merging Hugging Face Safetensors checkpoints.

The library focuses on **structural integrity and shard consistency**. It checks whether Safetensors files are structurally valid, whether tensor metadata matches the underlying data buffers, and whether sharded checkpoints agree with their index files.

It also supports merging a validated sharded checkpoint into a single Safetensors file without loading the complete tensor data into memory.

The project does not currently validate model architecture or guarantee that tensor values represent a functional model.

## Current functionality

### 1. Individual Safetensors files

Each inspected file is checked for:

- Minimum file size and a valid 8-byte header-length prefix.
- Header boundaries within the actual file.
- Valid UTF-8 and JSON header data.
- Valid tensor data offsets (`end >= start`).
- Recognized and supported tensor dtypes.
- Consistency between tensor shape, dtype, and declared data size.
- Valid handling of scalar and zero-sized tensors.
- Continuous tensor data layout, without gaps or overlapping non-empty ranges.
- Consistency between the declared tensor data and the actual data buffer length.

Tensor element counts and tensor storage byte sizes are accumulated separately.

### 2. Sharded checkpoints

For sharded checkpoints, the index file is used to determine the expected shard files and tensor locations.

The following consistency checks are performed:

- All referenced shard files must exist and be inspectable.
- Every tensors must reside in the shard declared by the index.
- Unexpected tensors not listed in the index are rejected.
- Duplicate tensor entries across shards are rejected.
- Tensors declared in the index but missing from the inspected shards are rejected.
- If `metadata.total_size` is present and can be read as a `u64` using `as_u64()`, it is compared against the aggregated tensor storage size in bytes.

Optional index metadata is not assumed to exist.

### 3. Sharded checkpoint merging

A validated sharded checkpoint can be merged into a single `.safetensors` file.

The merger:

- Uses the inspection report to obtain the validated tensor metadata and shard information.
- Concatenates the shard data buffers in sequence, streaming the bytes rather than loading all tensor data into memory.
- Recalculates each tensor's data offsets relative to its position in the combined data buffer.
- Generates a new Safetensors header containing the merged tensor metadata.
- Writes to a temporary file before publishing the result at the requested output path.
- Inspects the completed temporary file before renaming it to the final output path.

The merge operation therefore requires disk space for the output file, but does not require RAM proportional to the total model size.

The merger returns a report containing the inspection result for the merged file. This confirms that the generated file passes the inspector's structural checks.

**Current verification:** a merged checkpoint has been opened successfully with the Python `safetensors` library using `safe_open()` and tensor metadata access (`get_slice()`), without loading the tensor weights into memory.

The current merge validation checks structure and metadata. It does not independently calculate hashes or compare every output tensor payload against its source payload.

## Dtype support and limitations

The inspector currently uses a byte-per-element calculation for supported dtypes.

Supported dtype identifiers currently include:

| Dtype | Bytes per element |
|---|---:|
| F64, I64 | 8 |
| F32, I32 | 4 |
| F16, BF16, I16 | 2 |
| F8, I8, U8, BOOL | 1 |

This is an intentionally limited initial dtype implementation.

Additional Safetensors dtypes exist that are not yet supported (see the [Safetensors Dtype documentation](https://docs.rs/safetensors/latest/safetensors/tensor/enum.Dtype.html)). In particular, sub-byte formats cannot be validated using a simple integer byte-per-element multiplier and require dedicated size calculations.

Unknown dtypes (not listed by Safetensors) and known but unsupported dtypes (listed, but not implemented here) are not silently interpreted as another type.

## What is currently not validated

The inspector and merger currently do not:

- Validate model architecture against `config.json`.
- Check whether tensor names and shapes match a particular model architecture.
- Verify that tensor values are numerically meaningful or produce correct model outputs.
- Execute model inference or compare outputs against reference results.
- Guarantee that a structurally valid checkpoint represents a functional model.
- Validate the semantic correctness of all optional index metadata.
- Independently verify every copied tensor payload using hashes or byte-for-byte source/destination comparisons.

Structural validity, payload integrity, and model correctness are separate concerns.

## Planned functionality

Potential next development steps include:

- Architecture-aware validation using model configuration files.
- Additional dtype support, including formats that require bit-level size calculations.
- More comprehensive model-level consistency checks.
- Optional payload-integrity verification, for example through streaming hashes.

## Scope

The current implementation should be considered a **structural checkpoint inspector and sharded-checkpoint merger**, not a complete model validator.

A successful inspection means that the checked file structure, tensor metadata, data layout, and shard-index relationships are internally consistent. A successful merge additionally means that the generated file passes the same structural inspection.

Neither result establishes that the checkpoint contains correct or usable model weights.


## Hardware Restrictions & Scaling to Ultra-Large Models

This linear algebra checker uses an automated graph-tracing technique (via ONNX) to map the pure mathematical pathways of AI architectures without needing manual parameter registration.

### Local Development Limitations
Testing and validation for this repository were conducted locally on an 8B parameter model architecture (e.g., DeepSeek-R1-Distill-8B). Generating the mathematical blueprint requires instantiating the model structure in memory. Due to local laptop hardware limitations (VRAM/RAM), ultra-large configurations like the full 671B DeepSeek-V4 cannot be traced natively on consumer hardware.

### How to Scale to Large Server Architectures
If you have access to a high-end compute cluster (e.g., multi-GPU A100/H100 nodes), you can generate validation graphs for massive models by modifying the tracing device context:

1. Ensure your environment has sufficient shared CPU memory or utilizes multi-GPU sharding (via accelerate).
2. Run the graph extraction script with low_cpu_mem_usage=True or offload weights to disk during trace initialization.
3. Because our script sets export_params=False, the generated ONNX blueprint structure remains tiny (only a few megabytes), making it incredibly easy to copy off the cluster and run your .safetensors dimensional check back on a local machine.



For suggestions: KusaMukage@gmail.com
