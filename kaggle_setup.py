#!/usr/bin/env python3
"""
Kaggle environment setup script for Tina project
This script sets up the environment and downloads necessary models/data for Kaggle
"""

import os
import subprocess
import sys
from pathlib import Path
import json

def run_command(cmd, check=True, shell=True):
    """Run a command and return the result"""
    print(f"Running: {cmd}")
    try:
        result = subprocess.run(cmd, shell=shell, check=check, capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        return result
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {cmd}")
        print(f"Error: {e.stderr}")
        if check:
            raise
        return e

def setup_kaggle_environment():
    """Set up the Kaggle environment for Tina project"""
    
    print("Setting up Tina project for Kaggle...")
    
    # Check if we're in Kaggle environment
    is_kaggle = os.path.exists('/kaggle')
    if not is_kaggle:
        print("Warning: This doesn't appear to be a Kaggle environment")
    
    # Set up basic directories
    if is_kaggle:
        work_dir = Path('/kaggle/working')
        input_dir = Path('/kaggle/input/local-tina')  # Updated to specific dataset path
    else:
        work_dir = Path('.')
        input_dir = Path('./input')
    
    # Create necessary directories
    directories = [
        work_dir / 'project/rl-reasoning/Tina/ckpts',
        work_dir / 'project/rl-reasoning/Tina/datasets', 
        work_dir / 'project/rl-reasoning/Tina/outputs',
        work_dir / 'project/rl-reasoning/Tina/logs',
        work_dir / 'project/rl-reasoning/Tina/.cache',
        work_dir / 'project/rl-reasoning/Tina/.cache/huggingface/hub',
        work_dir / 'project/rl-reasoning/Tina/.cache/huggingface/datasets',
        work_dir / 'project/rl-reasoning/Tina/.cache/triton_cache',
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")
    
    # Set environment variables for Kaggle
    env_vars = {
        'CUDA_LAUNCH_BLOCKING': '1',
        'DS_LOG_LEVEL': 'error', 
        'TOKENIZERS_PARALLELISM': 'false',
        'NCCL_P2P_DISABLE': '1',
        'NCCL_SHM_DISABLE': '1',
        'NCCL_IB_DISABLE': '1',
        'MKL_THREADING_LAYER': 'GNU',
        'MKL_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
        'OMP_NUM_THREADS': '1',
        'HOME_PREFIX': str(work_dir / 'project'),
        'PROJECT_PREFIX': str(work_dir / 'project'),
        'SCRATCH_PREFIX': '/tmp',
        'PROJECT_NAME': 'rl-reasoning',
        'TOPIC_NAME': 'Tina',
        'CORE_POSTFIX': 'tina',
        'PROJECT_POSTFIX': 'rl-reasoning/Tina',
        'PROJECT_DIR': str(work_dir / 'project/rl-reasoning/Tina'),
        'HOME_DIR': str(work_dir / 'project/rl-reasoning/Tina'),
        'CKPT_DIR': str(work_dir / 'project/rl-reasoning/Tina/ckpts'),
        'DATA_DIR': str(work_dir / 'project/rl-reasoning/Tina/datasets'),
        'OUTPUT_DIR': str(work_dir / 'project/rl-reasoning/Tina/outputs'),
        'LOGGING_DIR': str(work_dir / 'project/rl-reasoning/Tina/logs'),
        'CACHE_DIR': str(work_dir / 'project/rl-reasoning/Tina/.cache'),
        'WANDB_CACHE_DIR': str(work_dir / 'project/rl-reasoning/Tina/.cache'),
        'TRITON_CACHE_DIR': str(work_dir / 'project/rl-reasoning/Tina/.cache/triton_cache'),
        'HF_HOME': str(work_dir / 'project/rl-reasoning/Tina/.cache/huggingface'),
        'HUGGINGFACE_HUB_CACHE': str(work_dir / 'project/rl-reasoning/Tina/.cache/huggingface/hub'),
        'HF_DATASETS_CACHE': str(work_dir / 'project/rl-reasoning/Tina/.cache/huggingface/datasets'),
        'WANDB_PROJECT': 'Tina',
        'WANDB_DIR': str(work_dir / 'project/rl-reasoning/Tina/outputs'),
    }
    
    # Set environment variables
    for key, value in env_vars.items():
        os.environ[key] = value
        print(f"Set {key}={value}")
    
    # Add to Python path
    python_paths = [
        str(work_dir / 'project/rl-reasoning/Tina'),
        str(work_dir / 'project/rl-reasoning/Tina/tina'),
    ]
    
    current_path = os.environ.get('PYTHONPATH', '')
    new_path = ':'.join(python_paths + [current_path] if current_path else python_paths)
    os.environ['PYTHONPATH'] = new_path
    print(f"Set PYTHONPATH={new_path}")
    
    return work_dir, env_vars

def install_packages():
    """Install required packages for Kaggle"""
    
    print("Installing required packages...")
    
    # List of packages to install
    packages = [
        'transformers==4.50.0',
        'accelerate==1.5.2', 
        'peft==0.15.0',
        'datasets==3.4.1',
        'trl==0.15.2',
        'bitsandbytes==0.45.3',
        'flash-attn==2.7.3',
        'deepspeed==0.16.4',
        'wandb==0.19.8',
        'sentence-transformers==3.4.1',
        'einops==0.8.1',
        'triton==3.1.0',
        'tiktoken==0.9.0',
        'safetensors==0.5.3',
        'huggingface-hub==0.35.0',
        'tokenizers==0.21.1',
        'simple-parsing==0.1.7',
        'schedulefree==1.4.1',
        'scikit-learn==1.6.1',
        'scipy==1.15.2',
        'seaborn==0.13.2',
        'matplotlib==3.10.1',
        'plotly==5.0.0rc2',
    ]
    
    # Install packages
    for package in packages:
        try:
            print(f"Installing {package}...")
            run_command(f"pip install {package}")
        except Exception as e:
            print(f"Warning: Failed to install {package}: {e}")
            continue
    
    # Try to install vllm (may fail on some Kaggle instances)
    try:
        print("Installing vllm...")
        run_command("pip install vllm==0.7.2", check=False)
    except:
        print("Warning: vllm installation failed. You may need to modify the config to use_vllm: false")

def setup_authentication():
    """Set up authentication for Hugging Face and Weights & Biases"""
    
    print("Setting up authentication...")
    
    # Check for Kaggle secrets (recommended way)
    hf_token = os.environ.get('HF_TOKEN')
    wandb_api_key = os.environ.get('WANDB_API_KEY')
    
    if not hf_token:
        print("Warning: HF_TOKEN not found in environment variables.")
        print("Please add your Hugging Face token to Kaggle secrets with key 'HF_TOKEN'")
        print("Or manually set it: export HF_TOKEN='your_token_here'")
    else:
        print("Found Hugging Face token in environment")
        run_command(f"huggingface-cli login --token {hf_token}")
    
    if not wandb_api_key:
        print("Warning: WANDB_API_KEY not found in environment variables.")
        print("Please add your Weights & Biases API key to Kaggle secrets with key 'WANDB_API_KEY'")
        print("Or manually set it: export WANDB_API_KEY='your_key_here'")
    else:
        print("Found Weights & Biases API key in environment")
        run_command(f"wandb login {wandb_api_key}")

def create_kaggle_config():
    """Create a Kaggle-optimized configuration file"""
    
    work_dir = Path('/kaggle/working') if os.path.exists('/kaggle') else Path('.')
    config_dir = work_dir / 'project/rl-reasoning/Tina/recipes/Qwen2.5-0.5B-Instruct/grpo'
    config_dir.mkdir(parents=True, exist_ok=True)
    
    # Kaggle-optimized configuration
    config = """# Kaggle-optimized configuration for Qwen2.5-0.5B-Instruct with STILL dataset
# check ./tina/config.py
model_post_train_dataset_name: still
model_post_train_type: grpo
rl_post_train_reward_funcs:
- length
- accuracy
rl_post_train_reward_weights:
- 1.0
- 2.0

# Model configs from trl
model_name_or_path: Qwen/Qwen2.5-0.5B-Instruct
attn_implementation: flash_attention_2
use_peft: true
lora_r: 8  # Reduced for Kaggle memory constraints
lora_alpha: 32  # Reduced proportionally
lora_dropout: 0.1
lora_target_modules:
- q_proj
- k_proj
- v_proj
- o_proj
- down_proj
- up_proj
- gate_proj

# GRPO trainer configs from trl - Kaggle optimized
bf16: true
use_vllm: false  # Disabled for Kaggle compatibility
gradient_accumulation_steps: 16  # Increased to maintain effective batch size
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
log_level: info
logging_first_step: true
logging_steps: 5  # Reduced logging frequency
logging_strategy: steps
push_to_hub: false
hub_strategy: every_save
hub_private_repo: true
hub_model_id: your_username  # TODO: Change this

learning_rate: 1e-05  # Conservative learning rate for stability
lr_scheduler_type: cosine_with_min_lr
lr_scheduler_kwargs:
  min_lr_rate: 0.1
max_prompt_length: 256  # Reduced for memory
max_completion_length: 768  # Reduced for memory
max_steps: 1000  # Reduced for Kaggle time limits
num_generations: 2  # Reduced for memory
num_train_epochs: 1
overwrite_output_dir: true
per_device_train_batch_size: 1  # Minimum batch size for memory
report_to:
- wandb

save_strategy: steps
save_steps: 100  # Less frequent saves
save_total_limit: 5  # Fewer checkpoints

seed: 42
temperature: 0.7
warmup_ratio: 0.1
dataloader_num_workers: 0  # No multiprocessing on Kaggle
remove_unused_columns: true
"""
    
    config_path = config_dir / 'train_model_kaggle.yaml'
    with open(config_path, 'w') as f:
        f.write(config)
    
    print(f"Created Kaggle-optimized config at: {config_path}")
    return config_path

def main():
    """Main setup function"""
    
    print("=" * 60)
    print("Setting up Tina project for Kaggle environment")
    print("=" * 60)
    
    # Set up environment
    work_dir, env_vars = setup_kaggle_environment()
    
    # Install packages
    install_packages()
    
    # Set up authentication
    setup_authentication()
    
    # Create Kaggle config
    config_path = create_kaggle_config()
    
    print("\n" + "=" * 60)
    print("Setup completed! Next steps:")
    print("=" * 60)
    print("1. Add your tokens to Kaggle secrets:")
    print("   - HF_TOKEN: Your Hugging Face token")
    print("   - WANDB_API_KEY: Your Weights & Biases API key")
    print("2. Copy the Tina project code to Kaggle")
    print("3. Run the training script:")
    print("   python /kaggle/working/project/rl-reasoning/Tina/tina/post_train_hf/grpo.py \\")
    print("     --config_path /kaggle/working/project/rl-reasoning/Tina/recipes/Qwen2.5-0.5B-Instruct/grpo/train_model_kaggle.yaml")
    print("\nEnvironment variables saved to kaggle_env.json for reference")
    
    # Save environment variables to file
    with open(work_dir / 'kaggle_env.json', 'w') as f:
        json.dump(env_vars, f, indent=2)

if __name__ == "__main__":
    main()
