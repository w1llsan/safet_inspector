//! This library provides a safety inspection of safetensors directly via rust

use std::collections::{HashMap, HashSet};
use std::collections::hash_map::Entry;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::io;
use std::io::{Seek, SeekFrom, Read, BufWriter, Write};
use thiserror::Error;
use serde::{Serialize, Deserialize};
use memmap2::Mmap;
use protobuf::Error;
use onnx_protobuf::{ModelProto, Message};

/// Custom errors
#[derive(Error, Debug)]
pub enum InspectorError {
    #[error("Failed to open file: {0}")]
    Io(#[from] std::io::Error),

    #[error("No models found.")]
    NoModelFound,

    #[error("Multiple .safetensors, but no .index.json file found")]
    MultipleSafetensorsButNoIndex,

    #[error("File is too small to contain a valid safetensors header")]
    FileTooSmall,

    #[error("Header size ({} bytes) exceeds total file capacity", size)]
    HeaderOutOfBounds { size: u64 },

    #[error("Header contains invalid UTF-8 formatting")]
    InvalidUtf8,

    #[error("Malformed Header, end {} smaller than start {}", end, start)]
    TensorMalformed { end: u64, start: u64},

    #[error("Unsupported or unknown tensor data type: {}", dtype)]
    UknownTensorDtype { dtype: String},

    #[error("Unsupported dtype detected: {}. Can not calculate size from this yet.", dtype)]
    UnsupportedTensorDtype { dtype: String },

    #[error("Overflow detected - Tensor entries in {} exceed u128!", shard_name)]
    ParameterCountOverflow { shard_name: String },

    #[error("Tensor shape {} does not match size {} given by data offsets", tensor_byte_size, calculated_shape)]
    TensorMisshaped { tensor_byte_size: u64, calculated_shape: u128 },

    #[error("Expected file length not met or not continuous")]
    TensorContinuityOrLength,

    #[error("File very big, number make trouble.")]
    FileSizeOverflow,

    #[error("Missing expected shard: {}", shard_path)]
    ExpectedShardMissing { shard_path: String },

    #[error("Duplicate tensor(name) found: {}", tensor_name)]
    DuplicateTensor { tensor_name: String},

    #[error("{} found in {}, but according to weight_map should be in {}", tensor_name, actual_shard, expected_shard)]
    TensorInWrongShard { tensor_name: String, actual_shard: String, expected_shard: String},

    #[error("{} found in {}, but is not listed in weight_map!", tensor_name, actual_shard)]
    UnexpectedTensor { tensor_name: String, actual_shard: String },

    #[error("Every found tensor exists exactly once in the index, but there seems to be tensors in the index that were not found!")]
    TensorIndexMismatch,

    #[error("Total size of tensor bytes {} does not match total size expected from index file {}", total_tensor_bytes, expected_size_value)]
    TotalSizeError { expected_size_value: u128, total_tensor_bytes: u128 },

    #[error("Failed to parse header JSON structure: {0}")]
    InvalidJson(#[from] serde_json::Error),
}

#[derive(Error, Debug)]
pub enum MergeError {
    #[error("Failed to open file: {0}")]
    Io(#[from] std::io::Error),

    #[error("Serde failed serialization {0}")]
    Serde(#[from] serde_json::Error),

    #[error("Failed to validate model ({}), can not unshard.", error)]
    ValidationFailedNoUnSharding { error: InspectorError },

    #[error("No Report found, can not unshard without data.")]
    NoReportFound,

    #[error("Can not unshard a single .safetensor! {:#?}", report)]
    AlreadyUnSharded { report: SafetInspectorReport },

    #[error("shard id seems to be out of bounce, shouldn't happen.")]
    InvalidShardReference,

    #[error("something is too big mate")]
    FileSizeOverflow,

    #[error("copying data failed, some bytes went missing")]
    IncompleteCopy,

    #[error("Could not validate created file! Oopsies")]
    PostMergeValidationFailed,

}

#[derive(Error, Debug)]
pub enum LinAError {
    #[error("Failed to open file: {0}")]
    Io(#[from] std::io::Error),

    #[error("Serde failed serialization: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("onnx failed: {0}")]
    Onnx(#[from] protobuf::Error),

    #[error("safet_inspector failed: {0}")]
    Safet(#[from] InspectorError),

    #[error("Quite frankly, no idea how this happened")]
    ThisShouldNeverHappen,

    #[error("unexpected onnx name prefix!")]
    UnexpectedONNXNamePrefix,

    #[error("Onnx name not found in total_tensors!")]
    OnnxNameNotFoundInTotalTensors,

    #[error("Could not find {} in weight_map!", expected_tensor_name)]
    TensorNotFoundInWeightmap { expected_tensor_name: String },

    #[error("Shape mismatch for {}! onnx expected: {:#?} but weight_map entry says: {:#?}", tensor_name, onnx_shape, weightmap_shape)]
    ShapeMismatch { tensor_name: String, onnx_shape: Vec::<usize>, weightmap_shape: Vec::<usize>},

    #[error("Dimension mismatch for {}! onnx expected: {} but weight_map says: {}", tensor_name, onnx_dim, weightmap_dim)]
    DimensionMismatch { tensor_name: String, onnx_dim: usize, weightmap_dim: usize},

}

//region structs
/// Structural report for a multi-file sharded model
#[derive(Debug, Clone)]
pub struct ShardedInspectorReport {
    pub metadata: Option<HashMap<String, serde_json::Value>>,
    pub total_tensors: HashMap<String, InspectedTensor>,
    pub found_shards: Vec<InspectedShard>,
    pub total_tensor_entries: u128,
}

/// Structural report for a single .safetensors file
#[derive(Debug, Clone)]
pub struct SafetInspectorReport {
    pub metadata: Option<HashMap<String, String>>,
    pub tensors: HashMap<String, TensorInfo>,
    pub header_end_byte: u64,
    pub tensor_fields_in_shard: u128,
    pub total_buffer_bytes: u64,
}

#[derive(Debug, Clone)]
pub enum Report {
    ShardedInspectorReport(ShardedInspectorReport),
    SafetInspectorReport(SafetInspectorReport),
}

/// Merge report when un-sharding
#[derive(Debug, Clone)]
pub struct MergeReport {
    pub report: SafetInspectorReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: (u64, u64),
}

#[derive(Debug, Clone)]
pub struct InspectedTensor {
    pub info: TensorInfo,
    pub source_shard: usize,
}

#[derive(Debug, Clone)]
pub struct InspectedShard {
    pub filename: String,
    pub header_end_byte: u64,
    pub total_buffer_bytes: u64,
}

#[derive(Debug, Deserialize)]
pub struct SafetensorsIndex {
    pub metadata: Option<HashMap<String, String>>,
    pub weight_map: HashMap<String, String>,
}

/// Private structural representation matching the Hugging Face JSON format exactly
#[derive(Debug, Serialize, Deserialize)]
struct RawHeaderLayout {
    #[serde(rename = "__metadata__", alias = "__metadata__")]
    metadata: Option<HashMap<String, String>>,
    #[serde(flatten)]
    tensors: HashMap<String, TensorInfo>,
}

#[derive(Debug, Deserialize)]
struct RawIndexHeaderLayout {
    #[serde(rename = "__metadata__", alias = "__metadata__")]
    metadata: Option<HashMap<String, serde_json::Value>>,
    weight_map: HashMap<String, String>,
}

/// safeguard for .tmp file deletion if unsharding fails
#[derive(Debug)]
struct DeleteOnDrop {
    path: PathBuf,
    active: bool,
}

impl DeleteOnDrop {
    fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for DeleteOnDrop {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// wip - for linear algebra verification
#[allow(unused)]
#[derive(Deserialize)]
struct RawModelConfig {
    model_type: String,
    architecture: Vec<String>,
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,

    #[serde(flatten)]    // fallback
    pub other_fields: std::collections::HashMap<String, serde_json::Value>,
}
//endregion

/// Inspects a (single) safetensors file using memmap2 (scales with header size, not model size)
pub fn inspect_file<P: AsRef<Path>>(path: P) -> Result<SafetInspectorReport, InspectorError> {
    let path_ref = path.as_ref();
    let path_string = path_ref.to_string_lossy().into_owned();
    let file = File::open(&path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            InspectorError::ExpectedShardMissing {
                shard_path: path_string.clone(),
            }
        } else {
            InspectorError::Io(err)
        }
    })?;
    let file_len = file.metadata()?.len();

    if file_len < 8 {
        return Err(InspectorError::FileTooSmall);
    }

    // Map the file into memory using OS page tables
    let mmap = unsafe { Mmap::map(&file)? };

    // Read the first 8 bytes as a little-endian unsigned 64-bit integer
    let header_size_bytes: [u8; 8] = mmap[0..8].try_into().unwrap();
    let header_size = u64::from_le_bytes(header_size_bytes);

    // Verify the header fits inside the actual file boundaries
    if 8 + header_size > file_len {
        return Err(InspectorError::HeaderOutOfBounds { size: header_size });
    }

    // Extract the header slice without allocating a new string buffer
    let header_end = 8 + header_size as usize;
    let header_slice = &mmap[8..header_end];

    // Convert the raw bytes into a string slice
    let header_str = std::str::from_utf8(header_slice)
        .map_err(|_| InspectorError::InvalidUtf8)?;

    // Parse the JSON string directly out of the memory-mapped slice
    let raw_header: RawHeaderLayout = serde_json::from_str(header_str)?;

    let mut max_end_offset = 0;
    let mut total_buffer_bytes: u64 = 0;
    let mut total_shard_parameters: u128 = 0;

    let mut ranges: HashMap<u64,u64> = HashMap::new();
    let mut ranges_counter = 0usize;

    for (_, tensor_info) in &raw_header.tensors {
        let (start, end) = tensor_info.data_offsets;
        if end < start {
            return Err(InspectorError::TensorMalformed { start, end })
        }

        let tensor_byte_size = end - start;
        if tensor_byte_size > 0 {
            if ranges.insert(start, end).is_some() {
                return Err(InspectorError::TensorContinuityOrLength);
            }
            ranges_counter += 1;
        }

        // Determine bytes of element based on dtype
        let dtype_bytes = match tensor_info.dtype.as_str() {
            "F32" | "I32" => 4,
            "F16" | "BF16" | "I16" => 2,
            "F8" | "I8" | "U8" | "BOOL" => 1,
            "F64" | "I64" => 8,
            "F4" | "F6_E2M3" | "F6_E3M2" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" | "F8_E4M3FNUZ" | "F8_E5M2FNUZ" | "U16" | "U32" | 
            "C64"=> {
                return Err(InspectorError::UnsupportedTensorDtype { dtype: tensor_info.dtype.to_string() })
            }
            dtype => return Err(InspectorError::UknownTensorDtype { dtype: dtype.to_string() }),
        };

        // Verify individual tensor shape bounds match the declared byte window (overflow protected)
        let shape_product = tensor_info.shape.iter()
            .try_fold(1u128, |acc, &dim| {
                acc.checked_mul(dim as u128)})
            .ok_or(InspectorError::ParameterCountOverflow { shard_name: path_string.clone() })?;

        let expected_bytes = shape_product
        .checked_mul(dtype_bytes as u128)
        .ok_or(InspectorError::ParameterCountOverflow { shard_name: path_string.clone() })?;
        total_shard_parameters += shape_product;

        if tensor_byte_size as u128 != expected_bytes {
            return Err(InspectorError::TensorMisshaped { tensor_byte_size, calculated_shape: expected_bytes });
        }

        // Track the physical end boundary
        if end > max_end_offset {
            max_end_offset = end;
        }

        // Accumulate total size to verify continuity later
        total_buffer_bytes += tensor_byte_size;
    }

    // Global continuity (this way it's O(N) again and not O(NlogN)) and file length integrity assertions
    let mut cursor = 0u64;
    let mut traversed = 0usize;
    if total_buffer_bytes == max_end_offset {
        while cursor < total_buffer_bytes {
            let Some(&next) = ranges.get(&cursor) else {
                return Err(InspectorError::TensorContinuityOrLength);
            };
            cursor = next;
            traversed += 1;
        }
    }
    if cursor != total_buffer_bytes || traversed != ranges_counter {
        return Err(InspectorError::TensorContinuityOrLength);
    } // if we did not throw here yet, we know the byte ranges are continuous

    let max_end_offset = u64::try_from(max_end_offset)
        .map_err(|_| InspectorError::FileSizeOverflow)?;

    let expected_file_len = 8u64
        .checked_add(header_size)
        .and_then(|len| len.checked_add(max_end_offset))
        .ok_or(InspectorError::FileSizeOverflow)?;

    if expected_file_len == file_len {
        Ok(SafetInspectorReport {
            metadata: raw_header.metadata,
            tensors: raw_header.tensors,
            header_end_byte: header_end as u64,
            tensor_fields_in_shard: total_shard_parameters,
            total_buffer_bytes: total_buffer_bytes,
        })
    } else {
        Err(InspectorError::TensorContinuityOrLength)
    }
}

/// Inspects a sharded model folder using the local index map
pub fn inspect_sharded_model<P: AsRef<Path>>(index_path: P) -> Result<ShardedInspectorReport, InspectorError> {
    let index_file = std::fs::File::open(&index_path)?;
    let index_reader = std::io::BufReader::new(index_file);

    let index: RawIndexHeaderLayout = serde_json::from_reader(index_reader)
        .map_err(|e| InspectorError::InvalidJson(e))?;

    let base_dir = index_path.as_ref().parent().unwrap_or(Path::new("."));

    // Collect the unique shard filenames expected by the index
    let expected_shards: HashSet<String> = index.weight_map.values().cloned().collect();
    let mut found_shards = Vec::<InspectedShard>::new();

    let mut total_tensors = HashMap::new();
    let mut total_tensor_entries = 0u128;
    let mut total_tensor_bytes = 0u128;

    let mut shard_id = 0usize;

    // Iterate through every expected shard file and inspect its header
    for shard_filename in &expected_shards {
        let shard_path = base_dir.join(shard_filename);

        let shard_report = inspect_file(&shard_path)?;

        total_tensor_entries = total_tensor_entries
            .checked_add(shard_report.tensor_fields_in_shard)
            .ok_or(InspectorError::ParameterCountOverflow { shard_name: "aggregation".to_string() })?;

        total_tensor_bytes = total_tensor_bytes
            .checked_add(shard_report.total_buffer_bytes as u128)
            .ok_or(InspectorError::ParameterCountOverflow { shard_name: "aggregation".to_string() })?;

        for (tensor_name, info) in shard_report.tensors {
            match index.weight_map.get(&tensor_name) {
                Some(expected_shard) => {
                    if expected_shard == shard_filename {
                        match total_tensors.entry(tensor_name) {
                            Entry::Occupied(entry) => {
                                return Err(InspectorError::DuplicateTensor { tensor_name: entry.key().clone() });
                            }
                            Entry::Vacant(entry) => {
                                entry.insert(InspectedTensor {info: info, source_shard: shard_id});
                            }
                        }
                    } else {
                    return Err(InspectorError::TensorInWrongShard {
                        tensor_name,
                        expected_shard: expected_shard.clone(),
                        actual_shard: shard_filename.clone() });
                    }
                }
                None => {
                    return Err(InspectorError::UnexpectedTensor {
                    tensor_name,
                    actual_shard: shard_filename.clone(),
                });
                }
            }
        }

        found_shards.push(InspectedShard{
            filename: shard_filename.clone(),
            header_end_byte: shard_report.header_end_byte,
            total_buffer_bytes: shard_report.total_buffer_bytes});
        shard_id += 1;
    }

    // Every tensor found appears exactly once in the index, so if len mismatches, there are tensors
    // in the index that we did not find!
    if total_tensors.len() != index.weight_map.len() {
        return Err(InspectorError::TensorIndexMismatch)
    }

    if let Some(expected_size) = index
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get("total_size"))
        .and_then(|value| value.as_u64()) {
            if expected_size as u128 != total_tensor_bytes {
                return Err(InspectorError::TotalSizeError {
                    expected_size_value: expected_size as u128,
                    total_tensor_bytes});
            }
    }

    Ok(ShardedInspectorReport {
        metadata: index.metadata,
        total_tensors,
        found_shards,
        total_tensor_entries,
    })
}

/// Merge to single .safetensor (undo sharding)
/// wrapper first, then actual un-sharding
pub fn unshard_model<P: AsRef<Path>, Q: AsRef<Path>>(model_path: P, output_path: Q) -> Result<MergeReport, MergeError> {
    match safet_inspector(&model_path) {
        Ok(Some(Report::ShardedInspectorReport(shard_report))) => {
            match merge_inspected_model(&shard_report, &model_path, &output_path) {
                Ok(report) => {
                    return Ok(report)
                }
                Err(e) => {
                    return Err(e)
                }
            }
        }
        Ok(Some(Report::SafetInspectorReport(file_report))) => {
            Err(MergeError::AlreadyUnSharded { report: file_report })
        }
        Ok(None) => {
            Err(MergeError::NoReportFound)
        }
        Err(e) => {
            Err(MergeError::ValidationFailedNoUnSharding { error: e })
        }
    }
}

/// Perform the actual merging with the given data
pub fn merge_inspected_model<P: AsRef<Path>, Q: AsRef<Path>>(report: &ShardedInspectorReport, model_path: P, output_path: Q) -> Result<MergeReport, MergeError> {
    let outpath_ref = output_path.as_ref();
    let temp_path = outpath_ref.with_extension("safetensors.tmp");

    if let Some(parent) = temp_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let output_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp_path)?;

    let mut safeguard = DeleteOnDrop::new(temp_path.clone());

    let mut dest_file = BufWriter::new(output_file);
    let inpath_ref = model_path.as_ref();

    //Construct a new combined tensor header
    let mut shard_base_offsets = Vec::new();
    let mut data_cursor = 0u64;

    for shard in &report.found_shards {
        shard_base_offsets.push(data_cursor);

        data_cursor = data_cursor
            .checked_add(shard.total_buffer_bytes)
            .ok_or(MergeError::FileSizeOverflow)?;
    }

    let mut out_tensordata = HashMap::<String, TensorInfo>::new();
    let out_meta = None; // for now

    for (tensor_name, tensor_data) in &report.total_tensors {
        let base_offset = *shard_base_offsets
            .get(tensor_data.source_shard)
            .ok_or(MergeError::InvalidShardReference)?;

        // Assign new sequential offsets
        let old_start = tensor_data.info.data_offsets.0;
        let old_end = tensor_data.info.data_offsets.1;

        let new_start = base_offset
            .checked_add(old_start)
            .ok_or(MergeError::FileSizeOverflow)?;

        let new_end = base_offset
            .checked_add(old_end)
            .ok_or(MergeError::FileSizeOverflow)?;

        let mut info = tensor_data.info.clone();
        info.data_offsets = (new_start, new_end);

        out_tensordata.insert(tensor_name.clone(), info);
    }

    // Write the new 8-byte header length and JSON header
    let out_header = RawHeaderLayout {metadata: out_meta, tensors: out_tensordata};

    let mut header_bytes = serde_json::to_vec(&out_header)?;
    let padding = (8 - (header_bytes.len() % 8)) % 8;
    header_bytes.resize(header_bytes.len() + padding, b' ');

    let header_len = u64::try_from(header_bytes.len())
        .map_err(|_| MergeError::FileSizeOverflow)?;

    dest_file.write_all(&header_len.to_le_bytes())?;
    dest_file.write_all(&header_bytes)?;

    // Copy each tensor's byte range from its original shard
    for shard in &report.found_shards {
        let source_path = inpath_ref.join(&shard.filename);

        let mut src_file = File::open(source_path)?;

        src_file.seek(SeekFrom::Start(shard.header_end_byte))?;

        let copied = io::copy(
            &mut src_file.take(shard.total_buffer_bytes),
            &mut dest_file,
        )?;

        if copied != shard.total_buffer_bytes {
            return Err(MergeError::IncompleteCopy);
        }
    }

    // Flush and sync, then rename the temporary output to its final destination
    dest_file.flush()?;
    dest_file.get_ref().sync_all()?;

    drop(dest_file);

    // Validate the resulting file
    let merge_report = match inspect_file(&temp_path) {
        Ok(report) => {
            MergeReport { report }
        }
        _ => {
        return Err(MergeError::PostMergeValidationFailed);
        }
    };

    std::fs::rename(&temp_path, outpath_ref)?;
    safeguard.disarm();

    Ok(merge_report)
}

/// Inspects data flow, i.e. is the linear algebra math mathing
pub fn onnx_lina_inspect<P: AsRef<Path>, Q: AsRef<Path>>(onnx_path: P, model_path: Q) -> Result<(), LinAError> {

    let mut onnx_file = File::open(onnx_path).map_err(|e| LinAError::Io(e))?;
    let mut buffer = Vec::new();
    onnx_file.read_to_end(&mut buffer).map_err(|e| LinAError::Io(e))?;
    let model: ModelProto = ModelProto::parse_from_bytes(&buffer).map_err(|e| LinAError::Onnx(e))?;

    /*
    let config_path = model_path.as_ref().join("config.json");
    let config_file = std::fs::File::open(&config_path).map_err(|e| LinAError::Io(e))?;
    let config_reader = std::io::BufReader::new(config_file);
    let config: RawModelConfig = serde_json::from_reader(config_reader).map_err(|e| LinAError::Serde(e))?;
    */

    // model -> onnx graph / report -> tensor data from safetensor files / config -> rawmodelconfig
    match safet_inspector(model_path.as_ref()) {
        Ok(Some(Report::SafetInspectorReport(_report))) => {
            if let Some(graph) = model.graph.as_ref() {
                for input in &graph.input {
                    // Ignore actual model inputs
                    if input.name == "input_ids" || input.name == "attention_mask"
                    {
                        continue;
                    }
                    //let tensor_name = normalize_onnx_name(&input.name)?;

                    todo!("do sharded first - then check against changes needed here")

                }
            }
        }
        Ok(Some(Report::ShardedInspectorReport(report))) => {
            if let Some(graph) = model.graph.as_ref() {
                let mut counter = 0usize;
                for input in &graph.input {
                    // Ignore actual model inputs
                    if input.name == "input_ids" || input.name == "attention_mask"
                    {
                        continue;
                    }
                    let tensor_name = normalize_onnx_name(&input.name)?;
                    if report.total_tensors.contains_key(&tensor_name) {

                    } else {
                        let prefix = "model.layers.1.mlp.experts."; // hardcoded for debugging
                        println!("ONNX parameter: {}", input.name);
                        println!("ONNX pprint: {:#?}", input);
                        matching_diagnostics(&report.total_tensors, prefix);
                        return Err(LinAError::OnnxNameNotFoundInTotalTensors)
                    }
                    counter+=1;
                }
/*
                for (tensor,_) in &report.total_tensors {
                    println!("total_tensor.name: {}", tensor);
                }
*/
                println!("Number of total_tensor entries: {}", &report.total_tensors.len());
                println!("Number of inputs from onnx model: {}", counter);

            }
        }
        Ok(None) => {
            return Err(LinAError::ThisShouldNeverHappen)
        }
        Err(e) => {
            return Err(LinAError::Safet(e))
        }
    }
    // if we did not throw yet, can print ok message here maybe - no report designed yet
    Ok(())
}

/// helper functions
fn normalize_onnx_name(name: &str) -> Result<String, LinAError> {
    name.strip_prefix("model.")
        .map(str::to_owned)
        .ok_or(LinAError::UnexpectedONNXNamePrefix)
}

fn matching_diagnostics(tensors: &HashMap<String, InspectedTensor>, prefix: &str) {
    let mut matches = 0usize;

    for (name, tensor) in tensors {
        if name.starts_with(prefix) {
            println!(
                "{} | shape: {:?}",
                name,
                tensor.info.shape
            );

            matches += 1;
        }
    }

    println!("Found {} matching tensors for '{}'", matches, prefix);
}

/// Inspects a provided (sharded) model path for safetensors
pub fn safet_inspector<P: AsRef<Path>>(path: P) -> Result<Option<Report>, InspectorError> {
    let mut index_file = Vec::new();
    let mut safetensor_files = Vec::new();

    for entry in fs::read_dir(path).map_err(|e| InspectorError::Io(e))? {
        let entry = entry.map_err(|e| InspectorError::Io(e))?;
        let file_path = entry.path();

        if let Some(file_name) = file_path.file_name().and_then(|n| n.to_str()) {
            if file_name.ends_with(".index.json") {
                index_file.push(file_path);
            } else if file_name.ends_with(".safetensors") {
                safetensor_files.push(file_path);
            }
        }
    }

    match (index_file.first(), safetensor_files.as_slice()) { 
        (Some(index_path), _) => {
            let result = inspect_sharded_model(index_path)?;
            Ok(Some(Report::ShardedInspectorReport(result)))
        }
        (None, [single_safetensor]) => {
            let result = inspect_file(single_safetensor)?;
            Ok(Some(Report::SafetInspectorReport(result)))
        }
        (None, safetensors) if safetensors.len() > 1 => {
        Err(InspectorError::MultipleSafetensorsButNoIndex)
        }
        _ => Err(InspectorError::NoModelFound),
    }
}

/// tested on Querit/Querit in gitignored /test folder
/// (hf download Querit/Querit --local-dir ./test)
/// now essentially only debug "tests" left for quick access
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_lina_of_model_via_onnx() {
        let test_path = Path::new("test");
        let Ok(_model_report) = safet_inspector(test_path) else {
            eprintln!("Error");
            panic!("shouldnt happen here");
        };
        let graph_path = Path::new("onnx_data/model.onnx");
        println!("Debug run at: {:?}", std::time::Instant::now()); // mimic new test run each execution
        match onnx_lina_inspect(graph_path, test_path) {
            Ok(report) => {
                println!("{:#?}", report);
            }
            Err(e) => {
                eprintln!("Error: {}", e);
            }
        }
    }

    #[test]
    fn debug_unshard_model() {
        let test_path = Path::new("test");
        let output_path = Path::new("unsharded/name.safetensors");
        println!("Debug run at: {:?}", std::time::Instant::now()); // mimic new test run each execution
        match unshard_model(test_path, output_path) {
            Ok(report) => {
                println!("{:#?}", report);
            }
            Err(e) => {
                eprintln!("MergeError: {}", e);
            }
        }
    }

    #[test]
    fn compare_reports_after_unsharding() {
        let test_path = Path::new("test/model.safetensors.index.json");
        let sharded_report = inspect_sharded_model(test_path).unwrap();

        let output_path = Path::new("unsharded/name.safetensors");
        let test2_path = Path::new("test");
        let merged_report = unshard_model(test2_path, output_path).unwrap();

        for (name, original) in &sharded_report.total_tensors {
            let merged = merged_report
                .report
                .tensors
                .get(name)
                .expect("Tensor missing from merged report");

            assert_eq!(original.info.dtype, merged.dtype);
            assert_eq!(original.info.shape, merged.shape);
        }
    }

    #[test]
    fn debug_safet_inspector() {
        let test_path = Path::new("test");
        println!("Debug run at: {:?}", std::time::Instant::now()); // mimic new test run each execution
        match safet_inspector(test_path) {
            Ok(report) => {
                println!("{:#?}", report);
            }
            Err(e) => {
                eprintln!("InspectorError: {}", e);
            }
        }
    }

    #[test]
    fn debug_inspect_sharded_model() {
        let test_path = Path::new("test/model.safetensors.index.json");
        println!("Debug run at: {:?}", std::time::Instant::now()); // mimic new test run each execution
        match inspect_sharded_model(test_path) {
            Ok(report) => {
                println!("{:#?}", report);
            }
            Err(e) => {
                eprintln!("InspectorError: {}", e);
            }
        }
    }

    #[test]
    fn debug_inspect_file() {
        let test_path = Path::new("test/model-00001-of-00002.safetensors");
        println!("Debug run at: {:?}", std::time::Instant::now()); // mimic new test run each execution
        match inspect_file(test_path) {
            Ok(report) => {
                println!("{:#?}", report);
            }
            Err(e) => {
                eprintln!("InspectorError: {}", e);
            }
        }
    }
}
