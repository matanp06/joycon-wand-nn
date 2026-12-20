import torch
import torch.nn as nn

class WandSpellNet(nn.Module):
    def __init__(self,class_number = 17, export_onnx = False):
        super().__init__()
        self.export_onnx = export_onnx
        self.class_number = class_number

        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels=6, out_channels=32, kernel_size=3),
            nn.ReLU(),
            nn.BatchNorm1d(num_features=32),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=2),
            nn.ReLU(),
            nn.BatchNorm1d(num_features=64),
            nn.MaxPool1d(kernel_size=2))

        self.gru = nn.GRU(64,hidden_size=48,batch_first=True)

        self.classifier = nn.Sequential(
            nn.Linear(in_features=49, out_features=32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(in_features=32, out_features=class_number)
        )

    def forward(self, seq, duration):
        seq = seq.permute(0, 2, 1)
        seq = self.conv_block(seq)
        seq = seq.permute(0, 2, 1)
        _,hidden = self.gru(seq)
        signature = hidden.squeeze(0)

        duration = torch.as_tensor(duration, dtype=seq.dtype, device=seq.device).reshape(seq.size(0), 1)
        combined = torch.cat([signature, duration], dim=1)
        logits = self.classifier(combined)

        if self.export_onnx:
            return torch.softmax(logits, dim=1),signature
        return logits

