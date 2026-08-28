import os
import argparse
import torch
import torch.nn.utils.prune as prune

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.student import get_student_model

def prune_model(model, prune_ratio=0.3):
    print(f"Applying unstructured pruning (L1) with ratio {prune_ratio}...")
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d) or isinstance(module, torch.nn.Linear):
            prune.l1_unstructured(module, name='weight', amount=prune_ratio)
            prune.remove(module, 'weight')
    return model

def quantize_model(model):
    print("Applying Dynamic INT8 Quantization...")
    # Dynamic quantization for linear layers (CPU friendly)
    quantized_model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear, torch.nn.Conv2d}, dtype=torch.qint8
    )
    return quantized_model

def export_onnx(model, save_path):
    print(f"Exporting model to ONNX: {save_path}")
    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model, 
        dummy_input, 
        save_path, 
        export_params=True, 
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'], 
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )

def main(args):
    # 1. Load Student Model
    model = get_student_model(model_name=args.student, num_classes=args.num_classes)
    if os.path.exists(args.model_path):
        model.load_state_dict(torch.load(args.model_path, map_location='cpu'))
    
    model.eval()
    
    # 2. Prune
    if args.prune_ratio > 0.0:
        model = prune_model(model, prune_ratio=args.prune_ratio)
        
    # 3. Quantize (Optional for ONNX via PyTorch, usually done via ORT but shown here for completeness)
    if args.quantize == 'INT8':
        model = quantize_model(model)
        
    # 4. Export
    os.makedirs('deploy', exist_ok=True)
    onnx_path = f"deploy/{args.student}_compressed.onnx"
    export_onnx(model, onnx_path)
    print("Deployment pipeline completed successfully!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='checkpoints/student_mobilenetv3_best.pth')
    parser.add_argument('--student', type=str, default='mobilenetv3')
    parser.add_argument('--num_classes', type=int, default=39)
    parser.add_argument('--prune_ratio', type=float, default=0.3)
    parser.add_argument('--quantize', type=str, choices=['NONE', 'INT8'], default='INT8')
    
    args = parser.parse_args()
    main(args)
