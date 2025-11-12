# Kaggle Files Summary for Tina Project

This document summarizes all the files created for running the Tina project on Kaggle with the Qwen2.5-0.5B-Instruct model.

## 📁 Files Overview

### Core Kaggle Files
1. **`kaggle_notebook_template.ipynb`** - Complete Jupyter notebook for Kaggle
2. **`kaggle_setup.py`** - Automated environment setup script  
3. **`kaggle_train.sh`** - Training execution script
4. **`kaggle_train_config.yaml`** - Kaggle-optimized training configuration
5. **`verify_kaggle_dataset.py`** - Dataset verification script
6. **`KAGGLE_SETUP_GUIDE.md`** - Detailed setup documentation
7. **`kaggle_requirements.txt`** - Required Python packages

## 🚀 Quick Start Steps

### 1. Create Kaggle Dataset
```bash
# Upload your entire Tina project folder to Kaggle as dataset 'local-tina'
# Structure: /kaggle/input/local-tina/Tina/[all project files]
```

### 2. Create Kaggle Notebook  
- Upload `kaggle_notebook_template.ipynb`
- Enable GPU (T4 x2 or P100)
- Add your `local-tina` dataset
- Add API keys to Kaggle secrets

### 3. Run the Notebook
- Execute cells step by step
- Monitor training progress
- Download results

## 📋 Key Configuration Changes

### Memory Optimizations
```yaml
# Kaggle-specific settings in kaggle_train_config.yaml
lora_r: 8                    # Reduced from 16
lora_alpha: 32               # Reduced from 64  
per_device_train_batch_size: 1  # Minimum for memory
gradient_accumulation_steps: 16 # Maintain effective batch size
max_steps: 1000             # Reduced from 5000
use_vllm: false             # Disabled for compatibility
```

### Path Structure
```bash
# Dataset (read-only)
/kaggle/input/local-tina/Tina/

# Working directory (read-write)  
/kaggle/working/project/rl-reasoning/Tina/

# Download package
/kaggle/working/tina_results/
```

## 🎯 Expected Training Results

### Performance Metrics
- **Training Time**: 30-90 minutes (1000 steps)
- **GPU Memory**: 8-12 GB usage
- **Model Size**: 2-4 MB (LoRA adapters only)
- **Improvement**: 10-25% on reasoning tasks

### Training Outputs
```bash
tina_results/
├── checkpoints/          # Trained LoRA adapters
│   ├── checkpoint-100/
│   ├── checkpoint-500/
│   └── checkpoint-1000/
├── outputs/              # Training logs and metrics
│   ├── training_log.txt
│   ├── metrics.json
│   └── wandb_logs/
├── training_summary.json # Experiment details
├── README.md            # Usage instructions
└── config.yaml          # Training configuration used
```

## 🔧 Troubleshooting Guide

### Common Issues

1. **Dataset Not Found**
   ```python
   # Verify dataset
   !python /kaggle/input/local-tina/Tina/verify_kaggle_dataset.py
   ```

2. **Out of Memory**
   ```yaml
   # Reduce in config
   per_device_train_batch_size: 1
   gradient_accumulation_steps: 32
   max_prompt_length: 128
   max_completion_length: 512
   ```

3. **Package Installation Fails**
   ```python
   # Skip problematic packages
   use_vllm: false
   # Continue without flash-attn if needed
   ```

4. **Training Stalls**
   ```python
   # Check GPU utilization
   !nvidia-smi
   
   # Monitor process
   !ps aux | grep python
   ```

## 📊 Model Usage After Training

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

# Load base model
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')
base_model = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen2.5-0.5B-Instruct',
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# Load trained adapter
model = PeftModel.from_pretrained(base_model, 'path/to/checkpoint')

# Generate response
inputs = tokenizer("What is 15 + 27?", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=100)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

## 🎉 Success Indicators

Your training is successful when you see:
- ✅ Dataset verification passes
- ✅ Model loads without OOM errors
- ✅ Loss decreases over training steps
- ✅ Reward scores increase
- ✅ Checkpoints are saved regularly
- ✅ Evaluation shows improved reasoning
- ✅ Download package is created

## 📚 Additional Resources

- **Original Paper**: [Tina: Tiny Reasoning Models via LoRA](https://arxiv.org/abs/2504.15777)
- **Base Model**: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- **LoRA Method**: [Low-Rank Adaptation](https://arxiv.org/abs/2106.09685)
- **GRPO Algorithm**: Group Relative Policy Optimization

---

**Ready to train!** 🚀 Upload your dataset, run the notebook, and enhance your small language model's reasoning capabilities!
