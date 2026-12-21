import torch
import torch.nn as nn
from torchvision import models


class CNNRNN(nn.Module):
    def __init__(
        self,
        num_classes=10,
        hidden_size=256,
        rnn_type="LSTM",
        pretrained=True,
        freeze_cnn=True
    ):
        super().__init__()

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)

        self.cnn = nn.Sequential(*list(resnet.children())[:-1])

        self.freeze_cnn = freeze_cnn

        if freeze_cnn:
            for param in self.cnn.parameters():
                param.requires_grad = False

        rnn_classes = {
            "LSTM": nn.LSTM,
            "GRU": nn.GRU,
            "RNN": nn.RNN
        }

        if rnn_type not in rnn_classes:
            raise ValueError("rnn_type must be LSTM, GRU, or RNN")

        self.rnn_type = rnn_type

        self.rnn = rnn_classes[rnn_type](
            input_size=512,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(self, x):
        batch_size, num_frames, channels, height, width = x.shape

        x = x.reshape(
            batch_size * num_frames, channels, height, width
        )

        if self.freeze_cnn:
            with torch.no_grad():
                features = self.cnn(x)
        else:
            features = self.cnn(x)

        features = features.flatten(1)
        features = features.reshape(batch_size, num_frames, 512)

        output, _ = self.rnn(features)

        final_output = output[:, -1, :]

        return self.classifier(final_output)


if __name__ == "__main__":
    model = CNNRNN()
    dummy_input = torch.randn(2, 8, 3, 224, 224)

    output = model(dummy_input)

    print("Model test successful!")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Total parameters:",
          sum(p.numel() for p in model.parameters()))
    print("Trainable parameters:",
          sum(p.numel() for p in model.parameters() if p.requires_grad))
