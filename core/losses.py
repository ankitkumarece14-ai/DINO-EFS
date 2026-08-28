import torch
import torch.nn as nn
import torch.nn.functional as F

class DistillationLoss(nn.Module):
    """
    Computes KD Loss = alpha * CrossEntropy + (1 - alpha) * KLDiv
    """
    def __init__(self, temperature=15.0, alpha=0.7):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.criterion_ce = nn.CrossEntropyLoss()
        self.criterion_kl = nn.KLDivLoss(reduction='batchmean')
        
    def forward(self, student_logits, teacher_logits, labels):
        # Hard Loss
        loss_ce = self.criterion_ce(student_logits, labels)
        
        # Soft Loss (KL Divergence)
        soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        
        loss_kl = self.criterion_kl(soft_student, soft_teacher) * (self.temperature ** 2)
        
        # Total loss
        loss = self.alpha * loss_ce + (1.0 - self.alpha) * loss_kl
        return loss
