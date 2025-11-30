use anyhow::Result;
use candle_core::{Device, Tensor, DType};
use candle_nn::VarBuilder;
use tokenizers::Tokenizer;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

mod config;
mod loader;
mod model;

use config::ModelConfig;
use model::GPTOSS;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_path = if args.len() > 1 {
        &args[1]
    } else {
        "gpt-oss-20b"
    };

    println!("Loading model from {}", model_path);
    
    let config_path = Path::new(model_path).join("config.json");
    if !config_path.exists() {
        println!("Config file not found at {:?}. Please provide a valid model path.", config_path);
        // Create dummy config for compilation check
        // return Ok(());
    }
    
    let config = if config_path.exists() {
        let file = File::open(&config_path)?;
        let reader = BufReader::new(file);
        serde_json::from_reader(reader)?
    } else {
        println!("Using default config as file not found.");
        ModelConfig::default()
    };

    println!("Config loaded: {:?}", config);

    let device = Device::Cpu;
    
    println!("Loading tokenizer...");
    let tokenizer_path = Path::new(model_path).join("tokenizer.json");
    let tokenizer = if tokenizer_path.exists() {
        Tokenizer::from_file(tokenizer_path).map_err(|e| anyhow::anyhow!(e))?
    } else {
        println!("Tokenizer file not found locally. Cannot proceed with generation.");
        return Ok(());
    };

    println!("Loading weights...");
    // If model path doesn't exist, this fails.
    if !Path::new(model_path).exists() {
         println!("Model path does not exist.");
         return Ok(());
    }

    let tensors = loader::load_checkpoint(model_path, &device)?;
    println!("Loaded {} tensors", tensors.len());

    let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);

    println!("Initializing model...");
    let mut model = GPTOSS::load(vb, config.clone())?;

    let prompt = "Hi";
    let full_prompt = format!("<|start|>user<|message|>{}<|end|><|start|>assistant", prompt);
    
    let encoding = tokenizer.encode(full_prompt, true).map_err(|e| anyhow::anyhow!(e))?;
    let tokens = encoding.get_ids();
    println!("Prompt tokens: {:?}", tokens);

    let mut all_tokens = tokens.to_vec();
    
    println!("Generating...");
    
    for _ in 0..100 {
        let next_token = {
             if model.current_pos == 0 {
                 let mut logits = Tensor::zeros((config.vocab_size,), DType::F32, &device)?;
                 for &t in &all_tokens {
                     logits = model.forward(t)?;
                 }
                 logits
             } else {
                 let last_token = *all_tokens.last().unwrap();
                 model.forward(last_token)?
             }
        };

        let next_token_id = argmax(&next_token)?;
        
        if next_token_id == 200002 { // EOS_TOKEN
            break;
        }
        
        all_tokens.push(next_token_id);
        
        let token_str = tokenizer.decode(&[next_token_id], true).map_err(|e| anyhow::anyhow!(e))?;
        print!("{}", token_str);
        use std::io::Write;
        std::io::stdout().flush()?;
    }
    
    println!("\nDone.");

    Ok(())
}

fn argmax(logits: &Tensor) -> Result<u32> {
    let logits_vec: Vec<f32> = logits.to_vec1()?;
    let mut max_val = f32::NEG_INFINITY;
    let mut max_idx = 0;
    for (i, &val) in logits_vec.iter().enumerate() {
        if val > max_val {
            max_val = val;
            max_idx = i;
        }
    }
    Ok(max_idx as u32)
}
