import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.dino_efs import DINO_EFS
from models.student import get_student_model
from core.losses import DistillationLoss

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on {device}")
    
    # 1. Load Teacher
    print(f"Loading Teacher DINO-EFS from {args.teacher_path}...")
    teacher = DINO_EFS(num_classes=args.num_classes).to(device)
    if os.path.exists(args.teacher_path):
        teacher.load_state_dict(torch.load(args.teacher_path, map_location=device))
    teacher.eval() # Teacher remains frozen
    
    # 2. Initialize Student
    print(f"Initializing Student Model: {args.student}")
    student = get_student_model(model_name=args.student, num_classes=args.num_classes).to(device)
    
    # 3. Optimization Setup
    criterion = DistillationLoss(temperature=args.temperature, alpha=args.alpha)
    optimizer = optim.AdamW(student.parameters(), lr=args.lr)
    
    # 4. Dummy Dataloader (Replace with actual Dataset)
    # Using random tensors for demonstration
    print("WARNING: Using dummy data for demonstration. Connect your PlantVillage dataset here.")
    dummy_data = [(torch.randn(3, 224, 224), torch.randint(0, args.num_classes, (1,)).item()) for _ in range(100)]
    dataloader = DataLoader(dummy_data, batch_size=args.batch_size, shuffle=True)
    
    # 5. Training Loop
    for epoch in range(args.epochs):
        student.train()
        epoch_loss = 0.0
        
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward passes
            with torch.no_grad():
                teacher_logits = teacher(images)
                
            student_logits = student(images)
            
            # Loss and backprop
            loss = criterion(student_logits, teacher_logits, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {epoch_loss/len(dataloader):.4f}")
        
    # Save student model
    os.makedirs('checkpoints', exist_ok=True)
    save_path = f"checkpoints/student_{args.student}_best.pth"
    torch.save(student.state_dict(), save_path)
    print(f"Student model saved to {save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher_path', type=str, default='checkpoints/teacher_best.pth')
    parser.add_argument('--student', type=str, default='mobilenetv3')
    parser.add_argument('--num_classes', type=int, default=39)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--temperature', type=float, default=15.0)
    parser.add_argument('--alpha', type=float, default=0.7)
    
    args = parser.parse_args()
    main(args)
