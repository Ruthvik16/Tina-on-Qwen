# Tina Project on Kaggle: Complete Setup Guide

This guide will help you port and run the Tina project on Kaggle for training the Qwen2.5-0.5B-Instruct model.

## 🎯 Project Overview

**Tina** is a research project that enhances reasoning capabilities in small language models using:
- **LoRA (Low-Rank Adaptation)** for parameter-efficient fine-tuning
- **GRPO (Group Relative Policy Optimization)** for reinforcement learning
- **Custom reward functions** for reasoning tasks

## 📋 Prerequisites

1. **Kaggle Account** with phone verification
2. **Hugging Face Account** and API token
3. **Weights & Biases Account** and API key (optional but recommended)
4. **GPU-enabled Kaggle notebook** (T4 x2 or P100 recommended)

## 🚀 Step-by-Step Setup

### Step 1: Create New Kaggle Notebook

1. Go to [Kaggle Notebooks](https://www.kaggle.com/code)
2. Click "New Notebook"
3. Choose "GPU T4 x2" or "GPU P100" accelerator
4. Set language to "Python"
5. Enable internet access

### Step 2: Add API Keys to Kaggle Secrets

1. Go to your Kaggle account settings
2. Navigate to "Secrets" section
3. Add these secrets:
   ```
   HF_TOKEN: your_hugging_face_token_here
   WANDB_API_KEY: your_wandb_api_key_here  (optional)
   ```

### Step 3: Upload Project as Kaggle Dataset

**Create a Kaggle Dataset (Recommended approach):**

1. **Prepare your project files**:
   - Ensure you have the complete Tina project directory
   - Include all the files: `tina/`, `scripts/`, `recipes/`, etc.
   - Make sure kaggle-specific files are included:
     - `kaggle_train.sh`
     - `kaggle_setup.py` 
     - `kaggle_train_config.yaml`
     - `verify_kaggle_dataset.py`

2. **Create Kaggle dataset**:
   - Go to [Kaggle Datasets](https://www.kaggle.com/datasets)
   - Click "New Dataset"
   - Upload your entire `Tina` project folder
   - Name the dataset `local-tina` 
   - Set it as public or private as needed
   - Add a good description and tags

3. **Add dataset to your notebook**:
   - In your Kaggle notebook, click "Add Data"
   - Search for your `local-tina` dataset
   - Add it to the notebook
   - Verify it appears in `/kaggle/input/local-tina/`

4. **Verify dataset structure**:
   ```python
   # Run this in your notebook to verify
   !python /kaggle/input/local-tina/Tina/verify_kaggle_dataset.py
   ```

### Step 4: Run Environment Setup

The project files are now accessible at `/kaggle/input/local-tina/Tina/`. The notebook will automatically copy them to the working directory and set up the environment.

```python
# The notebook handles this automatically, but you can also run:
!python /kaggle/input/local-tina/Tina/kaggle_setup.py
```

This script will:
- Create the proper directory structure in `/kaggle/working/`
- Copy files from input dataset to working directory  
- Set environment variables
- Install required packages
- Set up authentication
- Create Kaggle-optimized configs

### Step 5: Run Training

The training will use files from your uploaded dataset:

```python
# The training script automatically uses the dataset files
# All paths are handled automatically in the notebook
!bash /kaggle/working/project/rl-reasoning/Tina/kaggle_train.sh
```

**File Organization**:
- **Input Dataset**: `/kaggle/input/local-tina/Tina/` (read-only)
- **Working Directory**: `/kaggle/working/project/rl-reasoning/Tina/` (read-write)  
- **Outputs**: Generated in working directory during training

## 📊 Expected Outputs

### During Training

1. **Setup Phase** (5-10 minutes):
   - Environment variable configuration
   - Model and dataset downloading
   - LoRA adapter initialization

2. **Training Phase** (30-60 minutes):
   - GRPO training with reward optimization
   - Logging every 5 steps
   - Checkpoint saves every 100 steps

3. **Training Logs**:
   ```
   Step 1/1000: loss=2.45, reward=0.23, length_reward=0.15, accuracy_reward=0.31
   Step 5/1000: loss=2.31, reward=0.28, length_reward=0.18, accuracy_reward=0.38
   ...
   ```

### Final Outputs

1. **Model Checkpoints**:
   - Location: `/kaggle/working/project/rl-reasoning/Tina/ckpts/`
   - Contains LoRA adapters and training state

2. **Training Logs**:
   - Location: `/kaggle/working/project/rl-reasoning/Tina/outputs/training_log.txt`
   - Complete training history

3. **Wandb Dashboard** (if configured):
   - Training metrics and curves
   - Model performance graphs
   - Loss and reward progression

4. **Model Artifacts**:
   ```
   outputs/
   ├── training_log.txt
   ├── training_metrics.json
   └── wandb_logs/
   
   ckpts/
   ├── checkpoint-100/
   ├── checkpoint-200/
   └── ...
   ```

## ⚡ Kaggle-Specific Optimizations

The Kaggle configuration includes several optimizations:

1. **Memory Optimization**:
   - Reduced LoRA rank (8 vs 16)
   - Smaller batch sizes
   - Gradient accumulation for effective batch size
   - Disabled vLLM (memory intensive)

2. **Time Optimization**:
   - Reduced max steps (1000 vs 5000)
   - Less frequent logging and saving
   - Smaller sequence lengths

3. **Resource Management**:
   - Single GPU utilization
   - Conservative learning rates
   - Efficient attention implementation

## 🔧 Troubleshooting

### Common Issues

1. **Out of Memory Error**:
   ```python
   # Reduce batch size further
   per_device_train_batch_size: 1
   gradient_accumulation_steps: 32
   ```

2. **vLLM Installation Fails**:
   ```yaml
   # In config file, set:
   use_vllm: false
   ```

3. **Authentication Issues**:
   ```python
   # Manually set tokens
   import os
   os.environ['HF_TOKEN'] = 'your_token_here'
   !huggingface-cli login --token $HF_TOKEN
   ```

4. **Timeout Issues**:
   - Reduce `max_steps` to 500-1000
   - Increase `save_steps` to save progress
   - Use Kaggle's session persistence

## 📈 Performance Expectations

On Kaggle GPU T4 x2:
- **Setup time**: 5-10 minutes
- **Training time**: 30-90 minutes (depending on steps)
- **Memory usage**: 8-12 GB GPU memory
- **Expected improvement**: 5-15% on reasoning tasks

## 💡 Next Steps After Training

1. **Save Model to Kaggle Output**:
   ```python
   # Copy important files to /kaggle/working for download
   !cp -r /kaggle/working/project/rl-reasoning/Tina/ckpts /kaggle/working/
   !cp -r /kaggle/working/project/rl-reasoning/Tina/outputs /kaggle/working/
   ```

2. **Evaluate the Model**:
   ```python
   # Run evaluation on test datasets
   !python /kaggle/working/project/rl-reasoning/Tina/scripts/eval/run_eval_custom_tasks.py
   ```

3. **Upload to Hugging Face**:
   ```python
   # Push final model to Hugging Face Hub
   from transformers import AutoModelForCausalLM, AutoTokenizer
   # ... upload code
   ```

## 🎉 Success Metrics

Your training is successful when you see:
- Decreasing loss values
- Increasing reward scores
- Stable training without OOM errors
- Generated model checkpoints
- Improved performance on reasoning tasks

Happy training! 🚀
