import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.dino_efs import DINO_EFS
from models.e_cgleo import ECGLEO

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training Teacher on {device}")
    
    # 1. Initialize Teacher
    print(f"Initializing DINO-EFS Teacher with backbone: {args.backbone}")
    model = DINO_EFS(backbone_name=args.backbone, num_classes=args.num_classes).to(device)
    
    # 2. Optimization Setup (Only train EGA and Classifier)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()
    
    # 3. Dummy Dataloader (Replace with actual Dataset)
    print("WARNING: Using dummy data for demonstration. Connect your PlantVillage dataset here.")
    dummy_data = [(torch.randn(3, 224, 224), torch.randint(0, args.num_classes, (1,)).item()) for _ in range(100)]
    dataloader = DataLoader(dummy_data, batch_size=args.batch_size, shuffle=True)
    
    # 4. Feature Selection (Optional Offline Step)
    if args.apply_ecgleo:
        print("Applying E-CGLEO Feature Selection...")
        # Dummy accuracy evaluator
        def mock_accuracy_evaluator(mask):
            return 0.95 * (np.sum(mask) / len(mask)) # Mock
            
        ecgleo = ECGLEO(feature_dim=384, max_iters=args.max_iters)
        # Mock features
        import numpy as np
        mock_features = np.random.randn(100, 384)
        best_mask = ecgleo.optimize(mock_accuracy_evaluator, mock_features)
        
        # Apply mask to model
        model.feature_mask = torch.tensor(best_mask, dtype=torch.float32).to(device)
        print(f"Feature Selection complete. Selected {np.sum(best_mask)}/384 features.")
        
    # 5. Training Loop
    if not args.apply_ecgleo:
        for epoch in range(args.epochs):
            model.train()
            epoch_loss = 0.0
            
            for images, labels in dataloader:
                images, labels = images.to(device), labels.to(device)
                
                optimizer.zero_grad()
                logits = model(images)
                
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                
            print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {epoch_loss/len(dataloader):.4f}")
            
        # Save teacher model
        os.makedirs('checkpoints', exist_ok=True)
        save_path = f"checkpoints/teacher_best.pth"
        torch.save(model.state_dict(), save_path)
        print(f"Teacher model saved to {save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backbone', type=str, default='dino_vits16')
    parser.add_argument('--num_classes', type=int, default=39)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--apply_ecgleo', type=bool, default=False)
    parser.add_argument('--max_iters', type=int, default=50)
    
    args = parser.parse_args()
    main(args)
