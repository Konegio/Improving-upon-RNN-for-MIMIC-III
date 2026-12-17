"""BEHRT-style transformer over the codes of a single admission.

Each admission becomes one token sequence:

    [CLS]  dx_1 ... dx_n  pr_1 ... pr_m  rx_1 ... rx_k

Every token's input is (code embedding + code-type embedding), where the code type
(diagnosis / procedure / drug) plays the role of BEHRT's segment embedding. There is no
positional embedding: the codes inside an admission are treated as a set. A transformer
encoder lets every code attend to every other code (across types), and the [CLS] output
feeds a linear classifier.

Ablation: num_layers=0 removes the encoder, so codes never attend to each other; the admission
is then the mean of its (code + type) embeddings, followed by the same LayerNorm and classifier.

Only the current admission is used (earlier admissions are ignored), with the same
sample format as the baseline: sample[key] == [[codes of this admission]].
"""
from typing import Dict, List

import torch
import torch.nn as nn

from pyhealth.datasets import SampleEHRDataset
from pyhealth.models import BaseModel


class BEHRT(BaseModel):
    def __init__(
        self,
        dataset: SampleEHRDataset,
        feature_keys: List[str],
        label_key: str,
        mode: str,
        embedding_dim: int = 128,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.2,
        max_codes_per_type: int = 128,
    ):
        super().__init__(dataset=dataset, feature_keys=feature_keys, label_key=label_key, mode=mode)
        self.embedding_dim = embedding_dim
        self.max_codes_per_type = max_codes_per_type

        # one vocabulary + embedding table per code type, so "4019" as a diagnosis and as a
        # procedure can never collide
        self.feat_tokenizers = self.get_feature_tokenizers()
        self.label_tokenizer = self.get_label_tokenizer()
        self.embeddings = self.get_embedding_layers(self.feat_tokenizers, embedding_dim)

        # type 0 = [CLS], types 1..K = feature_keys in order
        self.type_embedding = nn.Embedding(len(feature_keys) + 1, embedding_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim) * 0.02)
        self.emb_dropout = nn.Dropout(dropout)

        # num_layers=0 is the "no attention" ablation: no encoder, the admission is represented
        # by the mean of its (code + type) embeddings instead of the [CLS] output
        self.num_layers = num_layers
        self.encoder = None
        if num_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=heads,
                dim_feedforward=4 * embedding_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(embedding_dim)
        self.fc = nn.Linear(embedding_dim, self.get_output_size(self.label_tokenizer))

    def _encode_type(self, key: str, type_id: int, batch: List[List[List[str]]]):
        """Embed the current admission's codes of one type -> (B, L, D) and padding mask (B, L)."""
        tokenizer = self.feat_tokenizers[key]
        # keep the last visit only (= current admission); drop duplicate codes, keep order
        visits = [[list(dict.fromkeys(sample[-1]))] for sample in batch]
        idx = tokenizer.batch_encode_3d(visits, max_length=(1, self.max_codes_per_type))
        idx = torch.tensor(idx, dtype=torch.long, device=self.device)[:, 0, :]  # (B, L)
        pad = idx == tokenizer.get_padding_index()
        x = self.embeddings[key](idx) + self.type_embedding(torch.full_like(idx, type_id))
        return x, pad

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        parts, pads = [], []
        for i, key in enumerate(self.feature_keys):
            x, pad = self._encode_type(key, i + 1, kwargs[key])
            parts.append(x)
            pads.append(pad)
        batch_size = parts[0].shape[0]

        cls_type = torch.zeros(batch_size, 1, dtype=torch.long, device=self.device)
        cls = self.cls_token.expand(batch_size, -1, -1) + self.type_embedding(cls_type)
        x = torch.cat([cls] + parts, dim=1)  # (B, 1 + L_total, D)
        pad = torch.cat([torch.zeros(batch_size, 1, dtype=torch.bool, device=self.device)] + pads, dim=1)

        if self.encoder is not None:
            h = self.encoder(self.emb_dropout(x), src_key_padding_mask=pad)
            patient_emb = self.final_norm(h[:, 0])
        else:  # no attention: masked mean over the code tokens (the [CLS] token is left out)
            h = self.emb_dropout(x[:, 1:])
            keep = (~pad[:, 1:]).unsqueeze(-1).float()
            patient_emb = self.final_norm((h * keep).sum(1) / keep.sum(1).clamp_min(1.0))

        logits = self.fc(patient_emb)
        y_true = self.prepare_labels(kwargs[self.label_key], self.label_tokenizer)
        loss = self.get_loss_function()(logits, y_true)
        y_prob = self.prepare_y_prob(logits)
        results = {"loss": loss, "y_prob": y_prob, "y_true": y_true, "logit": logits}
        if kwargs.get("embed", False):
            results["embed"] = patient_emb
        return results
