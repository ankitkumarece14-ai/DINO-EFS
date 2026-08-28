import torch
import torch.nn as nn
import torch.nn.functional as F

class EntropyGuidedAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=1, entropy_weight=0.1):
        super(EntropyGuidedAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.entropy_weight = entropy_weight
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, x):
        B, N, D = x.shape
        
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Attention scores
        scores = torch.bmm(q, k.transpose(1, 2)) / (self.embed_dim ** 0.5)
        attn = F.softmax(scores, dim=-1)
        
        # Entropy computation over attention
        # H = - sum(P * log P)
        entropy = -torch.sum(attn * torch.log(attn + 1e-9), dim=-1)
        
        # Normalize entropy
        norm_entropy = entropy / torch.log(torch.tensor(N, dtype=torch.float32, device=x.device))
        
        # Feature-level Entropy Reweighting
        weights = 1.0 - (self.entropy_weight * norm_entropy)
        weights = weights.unsqueeze(-1) # [B, N, 1]
        
        # Reweighted features
        reweighted_attn = attn * weights
        out = torch.bmm(reweighted_attn, v)
        
        return out, norm_entropy

class PrototypeClassifier(nn.Module):
    def __init__(self, embed_dim, num_classes, num_prototypes=4, tau=1.0):
        super(PrototypeClassifier, self).__init__()
        self.num_classes = num_classes
        self.num_prototypes = num_prototypes
        self.tau = tau
        
        # Learnable prototypes [C, M, D]
        self.prototypes = nn.Parameter(torch.randn(num_classes, num_prototypes, embed_dim))
        
    def forward(self, x):
        # Normalize input features
        x = F.normalize(x, p=2, dim=-1)
        
        # Normalize prototypes
        prototypes_norm = F.normalize(self.prototypes, p=2, dim=-1)
        
        # Compute Cosine Similarity [B, C, M]
        # x: [B, D], prototypes: [C, M, D]
        sim = torch.einsum('bd,cmd->bcm', x, prototypes_norm)
        
        # Prototype Aggregation (max over prototypes)
        sim_max, _ = torch.max(sim, dim=-1) # [B, C]
        
        # Logits
        logits = self.tau * sim_max
        return logits

class DINO_EFS(nn.Module):
    def __init__(self, backbone_name='dino_vits16', num_classes=39, num_prototypes=4, entropy_weight=0.1):
        super(DINO_EFS, self).__init__()
        # Load pre-trained self-supervised Vision Transformer (DINO/DINOv2)
        if backbone_name == 'dino_vits16':
            self.backbone = torch.hub.load('facebookresearch/dino:main', 'dino_vits16')
            embed_dim = 384
        elif backbone_name == 'dinov2_vits14':
            self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            embed_dim = 384
        else:
            raise ValueError(f"Unsupported backbone {backbone_name}")
            
        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        self.ega = EntropyGuidedAttention(embed_dim=embed_dim, entropy_weight=entropy_weight)
        self.classifier = PrototypeClassifier(embed_dim=embed_dim, num_classes=num_classes, num_prototypes=num_prototypes)
        
        # Optional mask for E-CGLEO feature selection
        self.feature_mask = None
        
    def forward(self, x):
        # Extract features
        # Note: In a real implementation, we would extract patch tokens.
        # For simplicity, we use the forward_features if available or CLS token.
        features = self.backbone.forward_features(x)
        tokens = features['x_norm_patchtokens'] if 'x_norm_patchtokens' in features else features
        cls_token = features['x_norm_clstoken'] if 'x_norm_clstoken' in features else features[:, 0]
        
        if len(tokens.shape) == 2:
            tokens = tokens.unsqueeze(1)
        
        # Apply EGA
        refined_tokens, _ = self.ega(tokens)
        
        # Aggregate
        final_repr = refined_tokens.mean(dim=1) + cls_token
        
        if self.feature_mask is not None:
            final_repr = final_repr * self.feature_mask
            
        logits = self.classifier(final_repr)
        return logits
