#!/usr/bin/env python3

import torch
from pathlib import Path

print("=== Checking Model Checkpoint Structure ===")

model_path = Path("src/models/best_model.pt")
if not model_path.exists():
    print("✗ Model file not found")
    exit(1)

print(f"✓ Model file exists: {model_path}")
print(f"Size: {model_path.stat().st_size / (1024*1024):.1f} MB")

try:
    checkpoint = torch.load(model_path, map_location='cpu')
    print(f"✓ Model loaded successfully")
    print(f"Checkpoint type: {type(checkpoint)}")
    
    if isinstance(checkpoint, dict):
        print(f"Checkpoint keys: {list(checkpoint.keys())}")
        
        # Check for common state dict keys
        for key in ['model_state_dict', 'state_dict', 'model']:
            if key in checkpoint:
                print(f"Found '{key}' in checkpoint")
                state_dict = checkpoint[key]
                if isinstance(state_dict, dict):
                    sample_keys = list(state_dict.keys())[:5]
                    print(f"Sample state dict keys: {sample_keys}")
                break
        else:
            # Assume the entire checkpoint is the state dict
            sample_keys = list(checkpoint.keys())[:5]
            print(f"Assuming entire checkpoint is state dict. Sample keys: {sample_keys}")
    else:
        print("Checkpoint is not a dictionary - might be direct state dict")
        
except Exception as e:
    print(f"✗ Error loading model: {e}")
    import traceback
    traceback.print_exc()
