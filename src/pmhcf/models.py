"""Shared lightweight CNN and explicit fusion ablations."""
import torch
from torch import nn
from torch.utils.data import Dataset

NEURAL_MODELS = ('cnn', 'hrv', 'baseline', 'context', 'delta', 'pmhcf', 'pmhcf5', 'pmhcf15',
                 'pmhcf_residual', 'pmhcf_residual5', 'pmhcf_residual15', 'baseline_capacity')
TRADITIONAL_MODELS = ('knn', 'svm', 'rf')
ALL_MODELS = NEURAL_MODELS + TRADITIONAL_MODELS


class WindowDataset(Dataset):
    def __init__(self, corpus, features, indices):
        self.corpus, self.features, self.indices = corpus, features, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, offset):
        i = int(self.indices[offset])
        x = {key: torch.from_numpy(value[i]) for key, value in self.features.items()}
        x['ecg'] = torch.from_numpy(self.corpus.ecg(i))
        return x, torch.tensor(self.corpus.labels[i], dtype=torch.float32)


def feature_mlp(inputs, width=32):
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(.1))


class ECGEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(1,16,9,stride=4,padding=4),nn.GroupNorm(4,16),nn.ReLU(),
            nn.Conv1d(16,32,7,stride=4,padding=3),nn.GroupNorm(4,32),nn.ReLU(),
            nn.Conv1d(32,64,5,stride=2,padding=2),nn.GroupNorm(8,64),nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(64,32),nn.ReLU())

    def forward(self, ecg):
        return self.layers(ecg)


class FusionModel(nn.Module):
    def __init__(self, name='pmhcf'):
        super().__init__()
        if name not in NEURAL_MODELS:
            raise ValueError(f'Unknown neural model: {name}')
        self.name = name
        if name != 'hrv': self.ecg_encoder = ECGEncoder()
        if name != 'cnn': self.hrv_encoder = feature_mlp(8)
        classifier_width = 32 if name in ('cnn','hrv') else 64
        if name == 'context':
            self.extra = feature_mlp(18)  # medians/MADs and two history masks
            classifier_width += 32
        elif name == 'delta':
            self.extra = feature_mlp(10)  # identical delta/mask inputs to PMHCF
            classifier_width += 32
        elif name.startswith('pmhcf') or name == 'baseline_capacity':
            self.temporal = nn.ModuleList([feature_mlp(4),feature_mlp(4)])
            self.gate = nn.Linear(32,1)
            # Preserve absolute current HRV as well as the personalized mixture.
            # The capacity control has exactly the same trainable architecture.
            if name.startswith('pmhcf_residual') or name == 'baseline_capacity':
                classifier_width += 32
        self.classifier = nn.Sequential(nn.Linear(classifier_width,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,1))

    def temporal_fusion(self, current_embedding, delta, mask):
        enabled = mask.bool().clone()
        if self.name in ('pmhcf5', 'pmhcf_residual5'): enabled[:,1] = False
        if self.name in ('pmhcf15', 'pmhcf_residual15'): enabled[:,0] = False
        # Zero masked payloads before computing embeddings: missing history cannot leak through.
        delta = delta * enabled.unsqueeze(-1)
        tokens = torch.stack([current_embedding, self.temporal[0](delta[:,0]),self.temporal[1](delta[:,1])],dim=1)
        available = torch.cat([torch.ones_like(enabled[:,:1]),enabled],dim=1)
        logits = self.gate(tokens).squeeze(-1).masked_fill(~available, float('-inf'))
        weights = torch.softmax(logits,dim=1)
        return (tokens * weights.unsqueeze(-1)).sum(dim=1), weights

    def forward(self, ecg, current, delta, mask, context, context_mask):
        if self.name == 'cnn': joined = self.ecg_encoder(ecg)
        elif self.name == 'hrv': joined = self.hrv_encoder(current)
        else:
            h = self.hrv_encoder(current)
            absolute = h
            if self.name == 'baseline_capacity':
                repeated = current[:, :4].unsqueeze(1).expand(-1, 2, -1)
                h, _ = self.temporal_fusion(h, repeated, torch.ones_like(mask))
            elif self.name.startswith('pmhcf'):
                h, _ = self.temporal_fusion(h,delta,mask)
            parts = [self.ecg_encoder(ecg), h]
            if self.name.startswith('pmhcf_residual') or self.name == 'baseline_capacity':
                parts.append(absolute)
            if self.name == 'context':
                parts.append(self.extra(torch.cat([context.flatten(1),context_mask],dim=1)))
            elif self.name == 'delta':
                parts.append(self.extra(torch.cat([delta.flatten(1),mask],dim=1)))
            joined = torch.cat(parts,dim=1)
        return self.classifier(joined).squeeze(-1)
