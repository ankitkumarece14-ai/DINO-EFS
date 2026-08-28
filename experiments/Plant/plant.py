import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from collections import Counter
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets, models
import warnings
import json
import time
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# Set random seeds
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================================
# DATA AUGMENTATION
# ============================================================
data_transforms = {
    'train': transforms.Compose([
         transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
         transforms.RandomHorizontalFlip(p=0.5),
         transforms.RandomVerticalFlip(p=0.3),
         transforms.RandomRotation(degrees=30),
         transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
         transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
         transforms.ToTensor(),
         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
         transforms.RandomErasing(p=0.3)
    ]),
    'val': transforms.Compose([
         transforms.Resize(256),
         transforms.CenterCrop(224),
         transforms.ToTensor(),
         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'test': transforms.Compose([
         transforms.Resize(256),
         transforms.CenterCrop(224),
         transforms.ToTensor(),
         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

class CustomImageDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __getitem__(self, index):
        path, label = self.samples[index]
        try:
            image = Image.open(path).convert("RGB")
        except (IOError, UnidentifiedImageError) as e:
            return self.__getitem__((index + 1) % len(self.samples))
        if self.transform:
            image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.samples)

# Data directory
data_dir = "C:\\Users\\nielitpatna\\Downloads\\plant\\Plant"

full_dataset = datasets.ImageFolder(root=data_dir, transform=None)
all_samples = full_dataset.samples
classes = full_dataset.classes
num_classes = len(classes)
print(f"Classes: {num_classes} - {classes}")

# Stratified split
class_indices = {}
for idx, (_, label) in enumerate(all_samples):
    if label not in class_indices:
        class_indices[label] = []
    class_indices[label].append(idx)

train_indices, val_indices, test_indices = [], [], []
for label, indices in class_indices.items():
    random.shuffle(indices)
    n = len(indices)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    train_indices.extend(indices[:n_train])
    val_indices.extend(indices[n_train:n_train+n_val])
    test_indices.extend(indices[n_train+n_val:])

train_samples = [all_samples[i] for i in train_indices]
val_samples = [all_samples[i] for i in val_indices]
test_samples = [all_samples[i] for i in test_indices]

print(f"Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}")

# Datasets
train_dataset = CustomImageDataset(train_samples, transform=data_transforms['train'])
val_dataset = CustomImageDataset(val_samples, transform=data_transforms['val'])
test_dataset = CustomImageDataset(test_samples, transform=data_transforms['test'])

# DataLoaders
batch_size = 32  # Reduced for larger models
num_workers = 0 if os.name == 'nt' else 4

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                          num_workers=num_workers, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                        num_workers=num_workers, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                         num_workers=num_workers, pin_memory=True)

# Class weights for imbalance
train_labels = [label for _, label in train_samples]
class_counts = Counter(train_labels)
total_samples = len(train_samples)
class_weights = torch.FloatTensor([total_samples / (num_classes * class_counts[i]) 
                                   for i in range(num_classes)]).to(device)

# ============================================================
# MODEL BUILDING FUNCTIONS
# ============================================================

def create_custom_cnn(num_classes):
    """Custom CNN from scratch"""
    class CustomCNN(nn.Module):
        def __init__(self, num_classes):
            super(CustomCNN, self).__init__()
            self.features = nn.Sequential(
                # Block 1
                nn.Conv2d(3, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(0.25),
                
                # Block 2
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(0.25),
                
                # Block 3
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(0.25),
                
                # Block 4
                nn.Conv2d(256, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(0.25),
            )
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(512, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(512, num_classes)
            )
        
        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x
    
    model = CustomCNN(num_classes)
    return model, "CustomCNN"

def create_vgg19(num_classes):
    """VGG19 with BatchNorm"""
    model = models.vgg19_bn(weights='IMAGENET1K_V1')
    # Freeze features
    for param in model.features.parameters():
        param.requires_grad = False
    # Unfreeze last conv block
    for param in model.features[25:].parameters():
        param.requires_grad = True
    
    model.classifier = nn.Sequential(
        nn.Linear(512 * 7 * 7, 4096),
        nn.ReLU(True),
        nn.Dropout(0.5),
        nn.Linear(4096, 4096),
        nn.ReLU(True),
        nn.Dropout(0.5),
        nn.Linear(4096, num_classes)
    )
    return model, "VGG19_BN"

def create_densenet121(num_classes):
    """DenseNet-121"""
    model = models.densenet121(weights='IMAGENET1K_V1')
    # Freeze features
    for param in model.features.parameters():
        param.requires_grad = False
    # Unfreeze last dense block
    for param in model.features.denseblock4.parameters():
        param.requires_grad = True
    
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )
    return model, "DenseNet121"

def create_efficientnet_b0(num_classes):
    """EfficientNet-B0"""
    model = models.efficientnet_b0(weights='IMAGENET1K_V1')
    # Unfreeze last 50 layers
    for param in list(model.features.parameters())[:-50]:
        param.requires_grad = False
    for param in list(model.features.parameters())[-50:]:
        param.requires_grad = True
    
    num_ftrs = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5, inplace=True),
        nn.Linear(num_ftrs, 512),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes)
    )
    return model, "EfficientNet-B0"

def create_efficientnet_b4(num_classes):
    """EfficientNet-B4 (Larger model)"""
    model = models.efficientnet_b4(weights='IMAGENET1K_V1')
    # Unfreeze last 100 layers for B4
    for param in list(model.features.parameters())[:-100]:
        param.requires_grad = False
    for param in list(model.features.parameters())[-100:]:
        param.requires_grad = True
    
    num_ftrs = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5, inplace=True),
        nn.Linear(num_ftrs, 512),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes)
    )
    return model, "EfficientNet-B4"

def create_resnet50(num_classes):
    """ResNet-50"""
    model = models.resnet50(weights='IMAGENET1K_V1')
    # Freeze all
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze layer4 and fc
    for param in model.layer4.parameters():
        param.requires_grad = True
    
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )
    return model, "ResNet50"

# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_model(model, model_name, num_epochs=30, patience=7):
    """Universal training function"""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    # Different optimizer settings for different models
    if model_name == "CustomCNN":
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    else:
        # Separate LR for pretrained features vs new layers
        feature_params = []
        new_params = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                if 'classifier' in name or 'fc' in name:
                    new_params.append(param)
                else:
                    feature_params.append(param)
        
        optimizer = optim.AdamW([
            {'params': feature_params, 'lr': 1e-5, 'weight_decay': 1e-4},
            {'params': new_params, 'lr': 1e-3, 'weight_decay': 1e-4}
        ])
    
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
    
    model = model.to(device)
    
    best_acc = 0.0
    patience_counter = 0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            if scaler:
                with torch.cuda.amp.autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels.data)
        
        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = running_corrects.double() / len(train_dataset)
        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc.item())
        # Validation
        model.eval()
        running_loss_val = 0.0
        running_corrects_val = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                
                if scaler:
                    with torch.cuda.amp.autocast():
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                
                running_loss_val += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                running_corrects_val += torch.sum(preds == labels.data)
        
        epoch_loss_val = running_loss_val / len(val_dataset)
        epoch_acc_val = running_corrects_val.double() / len(val_dataset)
        val_losses.append(epoch_loss_val)
        val_accs.append(epoch_acc_val.item())
        
        scheduler.step(epoch_acc_val)
        
        print(f"Epoch {epoch+1:2d}/{num_epochs} | "
              f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} | "
              f"Val Loss: {epoch_loss_val:.4f} Acc: {epoch_acc_val:.4f}")
        
        # Early stopping
        if epoch_acc_val > best_acc:
            best_acc = epoch_acc_val
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'best_acc': best_acc,
                'val_accs': val_accs
            }, f'best_{model_name}.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    training_time = time.time() - start_time
    
    # Load best model
    checkpoint = torch.load(f'best_{model_name}.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Test evaluation
    model.eval()
    test_corrects = 0
    test_preds, test_labels_list = [], []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            test_corrects += torch.sum(preds == labels.data)
            test_preds.extend(preds.cpu().numpy())
            test_labels_list.extend(labels.cpu().numpy())
    
    test_acc = test_corrects.double() / len(test_dataset)
    
    results = {
        'model_name': model_name,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'best_val_acc': best_acc,
        'test_acc': test_acc.item(),
        'training_time': training_time,
        'test_preds': test_preds,
        'test_labels': test_labels_list
    }
    
    print(f"\n{model_name} Results:")
    print(f"Best Val Acc: {best_acc:.4f}")
    print(f"Test Acc: {test_acc:.4f}")
    print(f"Training Time: {training_time/60:.2f} minutes")
    
    return model, results

# ============================================================
# TRAIN ALL MODELS
# ============================================================

models_to_train = [
    create_custom_cnn(num_classes),
    create_vgg19(num_classes),
    create_densenet121(num_classes),
    create_resnet50(num_classes),
    create_efficientnet_b0(num_classes),
    create_efficientnet_b4(num_classes),
]

all_results = {}
trained_models = {}

for model, name in models_to_train:
    try:
        trained_model, results = train_model(model, name, num_epochs=30, patience=7)
        all_results[name] = results
        trained_models[name] = trained_model
        
        # Clear GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"Error training {name}: {e}")
        continue

# ============================================================
# COMPARISON VISUALIZATION
# ============================================================

print(f"\n{'='*60}")
print("MODEL COMPARISON SUMMARY")
print(f"{'='*60}")

# Create comparison table
comparison_data = []
for name, res in all_results.items():
    comparison_data.append({
        'Model': name,
        'Best Val Acc (%)': f"{res['best_val_acc']*100:.2f}",
        'Test Acc (%)': f"{res['test_acc']*100:.2f}",
        'Training Time (min)': f"{res['training_time']/60:.2f}",
        'Epochs Trained': len(res['train_accs'])
    })

df_comparison = pd.DataFrame(comparison_data)
print("\n", df_comparison.to_string(index=False))

# Plot comparison
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Test accuracy comparison
ax1 = axes[0, 0]
models = list(all_results.keys())
test_accs = [all_results[m]['test_acc']*100 for m in models]
colors = plt.cm.Set3(np.linspace(0, 1, len(models)))
bars = ax1.bar(models, test_accs, color=colors)
ax1.set_ylabel('Test Accuracy (%)')
ax1.set_title('Test Accuracy Comparison')
ax1.set_ylim([0, 100])
for bar, acc in zip(bars, test_accs):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)
plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')

# Training time comparison
ax2 = axes[0, 1]
train_times = [all_results[m]['training_time']/60 for m in models]
bars = ax2.bar(models, train_times, color=colors)
ax2.set_ylabel('Training Time (minutes)')
ax2.set_title('Training Time Comparison')
for bar, time in zip(bars, train_times):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{time:.1f}', ha='center', va='bottom', fontsize=9)
plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')

# Accuracy vs Time scatter
ax3 = axes[0, 2]
scatter = ax3.scatter(train_times, test_accs, c=range(len(models)), cmap='Set3', s=200)
ax3.set_xlabel('Training Time (minutes)')
ax3.set_ylabel('Test Accuracy (%)')
ax3.set_title('Accuracy vs Training Time')
for i, model in enumerate(models):
    ax3.annotate(model, (train_times[i], test_accs[i]), 
                xytext=(5, 5), textcoords='offset points', fontsize=8)

# Training curves for all models
ax4 = axes[1, 0]
for name, res in all_results.items():
    ax4.plot(res['train_accs'], label=f"{name} (train)", linestyle='--', alpha=0.7)
    ax4.plot(res['val_accs'], label=f"{name} (val)", linewidth=2)
ax4.set_xlabel('Epoch')
ax4.set_ylabel('Accuracy')
ax4.set_title('Training Curves Comparison')
ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
ax4.grid(True, alpha=0.3)

# Loss curves
ax5 = axes[1, 1]
for name, res in all_results.items():
    ax5.plot(res['train_losses'], label=f"{name} (train)", linestyle='--', alpha=0.7)
    ax5.plot(res['val_losses'], label=f"{name} (val)", linewidth=2)
ax5.set_xlabel('Epoch')
ax5.set_ylabel('Loss')
ax5.set_title('Loss Curves Comparison')
ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
ax5.grid(True, alpha=0.3)

# Best model confusion matrix
ax6 = axes[1, 2]
best_model_name = max(all_results, key=lambda x: all_results[x]['test_acc'])
best_res = all_results[best_model_name]
cm = confusion_matrix(best_res['test_labels'], best_res['test_preds'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax6, cbar=False)
ax6.set_title(f'Confusion Matrix - {best_model_name}\n(Test Acc: {best_res["test_acc"]*100:.2f}%)')
ax6.set_xlabel('Predicted')
ax6.set_ylabel('True')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Detailed classification report for best model
print(f"\n{'='*60}")
print(f"BEST MODEL: {best_model_name}")
print(f"{'='*60}")
print(classification_report(best_res['test_labels'], best_res['test_preds'], target_names=classes))

# Save results to JSON
results_summary = {name: {
    'best_val_acc': float(res['best_val_acc']),
    'test_acc': float(res['test_acc']),
    'training_time_minutes': float(res['training_time']/60),
    'epochs': len(res['train_accs'])
} for name, res in all_results.items()}

with open('model_comparison_results.json', 'w') as f:
    json.dump(results_summary, f, indent=4)

print(f"\nResults saved to 'model_comparison_results.json' and 'model_comparison.png'")
print("Training complete!")