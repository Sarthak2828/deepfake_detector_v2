import torch
import torch.nn as nn
from torchvision import models


class TemporalClassifier(nn.Module):
    """
    CNN + LSTM temporal branch.

    A per-frame ResNet-18 backbone (ImageNet-pretrained, fine-tuned -- NOT
    frozen) extracts spatial features from each frame in the sequence
    independently; an LSTM then models how those features evolve across the
    16-frame sequence. The LSTM's final hidden state is the temporal
    embedding.

    train_temporal.py uses a lower learning rate for cnn_backbone than for
    the LSTM/classifier head (standard fine-tuning practice), so the
    pretrained features aren't destroyed by a few epochs on a comparatively
    small dataset before the newly-initialized LSTM has learned to use them.

    forward(x) returns (embedding, logits), matching SemanticClassifier's
    contract exactly:
      - embedding: [B, embedding_dim] — the representation Phase 3 (Feature
        Fusion) will concatenate with the semantic embedding. Defaults to
        256 to match SemanticClassifier and config.yaml's
        models.temporal.features_dim.
      - logits: [B, 2] — real/fake scores, for standalone training/eval of
        this branch before fusion exists.

    Input: x of shape [B, T, 3, 224, 224] (T=16 by default) ordered RGB frame
    sequences (face-cropped and ImageNet-normalized — see temporal_dataset.py).
    Note: Farneback optical flow is available as a separate optional
    preprocessing stream (src/preprocessing/optical_flow.py); this classifier
    operates directly on the temporally ordered RGB face-crop sequence using
    ResNet-18 + LSTM (1-layer unidirectional by default to match
    config/config.yaml and saved_models/temporal_checkpoint.pth).
    """

    def __init__(
        self,
        cnn_feature_dim=512,
        embedding_dim=256,
        hidden_size=None,
        lstm_layers=1,
        bidirectional=False,
        num_classes=2,
        pretrained=True,
    ):
        super().__init__()

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)
        # Drop the final classification layer — we only want pooled features.
        self.cnn_backbone = nn.Sequential(*list(resnet.children())[:-1])  # -> [B, 512, 1, 1]

        self.cnn_feature_dim = cnn_feature_dim
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size if hidden_size is not None else embedding_dim
        self.lstm_layers = lstm_layers
        self.bidirectional = bidirectional
        self.num_classes = num_classes

        self.lstm = nn.LSTM(
            input_size=cnn_feature_dim,
            hidden_size=self.hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        lstm_out_dim = self.hidden_size * (2 if bidirectional else 1)
        # Keep projection optional so default (hidden_size=256, bidirectional=False)
        # retains exact state_dict compatibility with saved_models/temporal_checkpoint.pth.
        self.projection = (
            nn.Linear(lstm_out_dim, embedding_dim)
            if lstm_out_dim != embedding_dim
            else None
        )

        self.classifier_head = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        if x.ndim != 5 or x.shape[2] != 3:
            raise ValueError(
                f"Expected temporal input tensor [B, T, 3, H, W], got shape {tuple(x.shape)}."
            )
        batch_size, num_frames, channels, height, width = x.shape

        # Run the CNN backbone on every frame in one batched pass:
        # [B, T, 3, H, W] -> [B*T, 3, H, W]
        x = x.view(batch_size * num_frames, channels, height, width)

        features = self.cnn_backbone(x)  # [B*T, 512, 1, 1]

        features = features.view(batch_size, num_frames, self.cnn_feature_dim)  # [B, T, 512]

        # LSTM over the frame sequence. Extract final hidden state cleanly for
        # unidirectional or bidirectional stacks.
        _, (hidden, _) = self.lstm(features)
        if self.bidirectional:
            # hidden: [num_layers * 2, B, hidden_size] -> concat final forward/backward
            embedding = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            embedding = hidden[-1]

        if self.projection is not None:
            embedding = self.projection(embedding)

        if embedding.shape[1] != self.embedding_dim:
            raise AssertionError(
                f"Temporal embedding dim mismatch: expected {self.embedding_dim}, got {embedding.shape[1]}"
            )

        logits = self.classifier_head(embedding)

        return embedding, logits
