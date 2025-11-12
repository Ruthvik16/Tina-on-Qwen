#!/usr/bin/env python3
"""
Kaggle Dataset Verification Script for Tina Project
This script verifies that the Tina project dataset is properly uploaded and accessible
"""

import os
from pathlib import Path

def verify_kaggle_dataset():
    """Verify that the Tina dataset is properly set up in Kaggle"""
    
    print("🔍 Verifying Kaggle Dataset Setup")
    print("=" * 50)
    
    # Check if we're in Kaggle
    is_kaggle = os.path.exists('/kaggle')
    print(f"Environment: {'Kaggle' if is_kaggle else 'Local'}")
    
    if not is_kaggle:
        print("⚠️ Not running in Kaggle environment")
        return False
    
    # Expected paths
    input_dataset_path = Path('/kaggle/input/local-tina')
    tina_project_path = input_dataset_path / 'Tina'
    
    print(f"\nChecking for dataset at: {input_dataset_path}")
    
    # Check if dataset exists
    if not input_dataset_path.exists():
        print("❌ Dataset 'local-tina' not found in /kaggle/input/")
        print("\n📋 Setup Instructions:")
        print("1. Create a new Kaggle dataset")
        print("2. Upload your Tina project folder")
        print("3. Name the dataset 'local-tina'")
        print("4. Add the dataset to this notebook")
        return False
    
    print("✅ Dataset directory found")
    
    # Check if Tina folder exists
    if not tina_project_path.exists():
        print("❌ Tina folder not found in dataset")
        print(f"\nContents of {input_dataset_path}:")
        for item in input_dataset_path.iterdir():
            print(f"  {item.name}")
        print("\n💡 Make sure you uploaded the 'Tina' project folder to your dataset")
        return False
    
    print("✅ Tina project folder found")
    
    # Check essential files
    essential_files = [
        'tina/post_train_hf/grpo.py',
        'tina/config.py',
        'tina/utils/constant.py',
        'recipes/',
        'scripts/',
        'kaggle_train.sh',
        'kaggle_setup.py'
    ]
    
    print(f"\nVerifying essential files in {tina_project_path}:")
    missing_files = []
    
    for file_path in essential_files:
        full_path = tina_project_path / file_path
        if full_path.exists():
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path}")
            missing_files.append(file_path)
    
    # Show dataset size
    try:
        total_files = len(list(tina_project_path.rglob('*')))
        total_size = sum(f.stat().st_size for f in tina_project_path.rglob('*') if f.is_file())
        size_mb = total_size / 1024 / 1024
        print(f"\n📊 Dataset Statistics:")
        print(f"   Total files: {total_files}")
        print(f"   Total size: {size_mb:.2f} MB")
    except Exception as e:
        print(f"⚠️ Could not calculate dataset size: {e}")
    
    # Final assessment
    if missing_files:
        print(f"\n❌ Verification failed! Missing {len(missing_files)} essential files:")
        for file in missing_files:
            print(f"   - {file}")
        print("\n💡 Please upload the complete Tina project to your dataset")
        return False
    else:
        print(f"\n✅ All essential files found!")
        print("🎉 Dataset verification successful!")
        print("You can now proceed with the training notebook.")
        return True

def show_sample_structure():
    """Show the expected dataset structure"""
    
    print("\n📁 Expected Dataset Structure:")
    print("""
    /kaggle/input/local-tina/
    └── Tina/
        ├── tina/
        │   ├── post_train_hf/
        │   │   ├── grpo.py
        │   │   └── ...
        │   ├── utils/
        │   │   ├── constant.py
        │   │   └── ...
        │   └── config.py
        ├── recipes/
        │   └── Qwen2.5-0.5B-Instruct/
        │       └── grpo/
        ├── scripts/
        │   ├── train/
        │   ├── eval/
        │   └── set/
        ├── kaggle_train.sh
        ├── kaggle_setup.py
        ├── kaggle_train_config.yaml
        └── README.md
    """)

if __name__ == "__main__":
    print("Kaggle Dataset Verification for Tina Project")
    print("=" * 60)
    
    # Run verification
    success = verify_kaggle_dataset()
    
    if not success:
        show_sample_structure()
        
        print("\n🆘 Troubleshooting Tips:")
        print("1. Ensure you've created a Kaggle dataset named 'local-tina'")
        print("2. Upload the complete Tina project folder")
        print("3. Add the dataset to your notebook via 'Add Data'")
        print("4. Re-run this verification script")
    else:
        print("\n🚀 Ready to start training!")
        print("You can now run the main training notebook cells.")
        
    print("\n" + "=" * 60)
