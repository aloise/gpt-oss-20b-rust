use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use safetensors::SafeTensors;
use safetensors::tensor::{TensorView, Dtype as SafeDtype};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use memmap2::MmapOptions;

const FP4_VALUES: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub fn load_checkpoint(path: &str, device: &Device) -> Result<HashMap<String, Tensor>> {
    let path = Path::new(path);
    let file_path = if path.is_dir() {
        path.join("model.safetensors")
    } else {
        path.to_path_buf()
    };

    if !file_path.exists() {
        return Err(anyhow::anyhow!("Checkpoint file not found: {:?}", file_path));
    }

    let file = File::open(&file_path).context(format!("Failed to open {}", file_path.display()))?;
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    let safetensors = SafeTensors::deserialize(&mmap)?;

    let mut tensors = HashMap::new();
    let mut processed_names = Vec::new();

    // Helper to check if a name has been processed
    let is_processed = |name: &str, processed: &[String]| -> bool {
        processed.contains(&name.to_string())
    };

    for (name, view) in safetensors.tensors() {
        if is_processed(&name, &processed_names) {
            continue;
        }

        if name.ends_with(".blocks") {
            let base_name = &name[..name.len() - 7];
            let scales_name = format!("{}.scales", base_name);

            if let Ok(scales_view) = safetensors.tensor(&scales_name) {
                // This is an MXFP4 tensor - dequantize it
                let blocks = view.data();
                let scales_bytes = scales_view.data();
                
                // Convert scales bytes to i32 (Little Endian)
                let scales: Vec<i32> = scales_bytes
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();

                let shape = view.shape();
                
                let dequantized = dequantize_mxfp4(blocks, &scales, shape)?;
                let tensor = Tensor::from_vec(dequantized, shape_to_output_shape(shape), device)?;
                
                tensors.insert(base_name.to_string(), tensor);
                processed_names.push(name.to_string());
                processed_names.push(scales_name);
            } else {
                // Just a regular tensor that happens to end with .blocks
                let tensor = load_tensor_from_view(&view, device)?;
                tensors.insert(name.to_string(), tensor);
                processed_names.push(name.to_string());
            }
        } else if name.ends_with(".scales") {
            let base_name = &name[..name.len() - 7];
            let blocks_name = format!("{}.blocks", base_name);
             if safetensors.tensor(&blocks_name).is_ok() {
                 // Check if this has a corresponding .blocks
                 continue;
             } else {
                let tensor = load_tensor_from_view(&view, device)?;
                tensors.insert(name.to_string(), tensor);
                processed_names.push(name.to_string());
             }
        } else {
            let tensor = load_tensor_from_view(&view, device)?;
            tensors.insert(name.to_string(), tensor);
            processed_names.push(name.to_string());
        }
    }

    Ok(tensors)
}

fn load_tensor_from_view(view: &TensorView, device: &Device) -> Result<Tensor> {
    let shape = view.shape();
    match view.dtype() {
        SafeDtype::F32 => {
            let data = view.data();
            let data: Vec<f32> = data.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Tensor::from_vec(data, shape, device).map_err(|e| e.into())
        },
        SafeDtype::BF16 => {
             let data = view.data();
             // Convert bfloat16 to float32 (stored as little-endian uint16)
             let data: Vec<f32> = data.chunks_exact(2)
                .map(|c| {
                    let u = u16::from_le_bytes([c[0], c[1]]);
                    let u32_val = (u as u32) << 16;
                    f32::from_bits(u32_val)
                })
                .collect();
             Tensor::from_vec(data, shape, device).map_err(|e| e.into())
        },
        _ => Err(anyhow::anyhow!("Unsupported dtype: {:?}", view.dtype())),
    }
}

fn dequantize_mxfp4(blocks: &[u8], scales: &[i32], shape: &[usize]) -> Result<Vec<f32>> {
    if shape.len() < 2 {
        return Err(anyhow::anyhow!("Invalid shape for MXFP4 blocks: {:?}", shape));
    }
    let b = shape[shape.len() - 1];
    
    let total_elements = blocks.len();
    let rows_total = total_elements / b;
    
    if scales.len() != rows_total {
        return Err(anyhow::anyhow!("Scales length {} does not match blocks rows {}", scales.len(), rows_total));
    }

    let mut out = Vec::with_capacity(rows_total * b * 2);

    for i in 0..rows_total {
        let scale_exp = scales[i] - 127;
        let scale_factor = (2.0f32).powi(scale_exp);
        
        let block_chunk = &blocks[i*b .. (i+1)*b];
        
        for &byte in block_chunk {
            // Extract low and high nibbles (4-bit values from each byte)
            let low = byte & 0x0F;
            let high = byte >> 4;
            
            // Look up mantissa values
            // Apply exponent scaling: mantissa * 2^exponent
            out.push(FP4_VALUES[low as usize] * scale_factor);
            out.push(FP4_VALUES[high as usize] * scale_factor);
        }
    }

    Ok(out)
}

fn shape_to_output_shape(shape: &[usize]) -> Vec<usize> {
    let mut out_shape = shape.to_vec();
    if let Some(last) = out_shape.last_mut() {
        *last *= 2;
    }
    out_shape
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dequantize_simple() {
        // 1 byte block, value 0x10 (low=0, high=1)
        // FP4[0] = 0.0, FP4[1] = 0.5
        // Scale = 127 -> exp 0 -> factor 1.0
        let blocks: Vec<u8> = vec![0x10]; 
        let scales: Vec<i32> = vec![127];
        let shape = vec![1, 1]; // 1 row, 1 col (byte)
        
        let out = dequantize_mxfp4(&blocks, &scales, &shape).unwrap();
        
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], 0.0); // low (0)
        assert_eq!(out[1], 0.5); // high (1)
    }

    #[test]
    fn test_dequantize_scale() {
        // 0x22 -> low=2, high=2. FP4[2] = 1.0
        // Scale = 128 -> exp 1 -> factor 2.0
        // Result should be 2.0, 2.0
        let blocks: Vec<u8> = vec![0x22];
        let scales: Vec<i32> = vec![128];
        let shape = vec![1, 1];
        
        let out = dequantize_mxfp4(&blocks, &scales, &shape).unwrap();
        assert_eq!(out[0], 2.0);
        assert_eq!(out[1], 2.0);
    }
}
