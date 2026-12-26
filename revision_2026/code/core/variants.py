"""Matched stage-4 interventions; unchanged 96-channel inner width and projections."""
import torch.nn as nn
from models.custom_efficientnet.attention_hub import AttentionHubV2
from models.custom_efficientnet.kan import KANAttention

class MatchedHub(AttentionHubV2):
    def __init__(self, variant):
        super().__init__(96,112)
        self.variant=variant
        if variant=='triplet_kan': self.kan=KANAttention(96)
        if variant in ('identity','se'): self.triplet=nn.Identity()
        if variant in ('identity','triplet','triplet_kan'): self.se=nn.Identity()
    def forward(self,x):
        x=self.reduce(x)
        if self.variant=='parallel': x=(self.triplet(x)+self.se(x))/2
        elif self.variant=='se_triplet': x=self.triplet(self.se(x))
        elif self.variant=='triplet_kan': x=self.kan(self.triplet(x))
        else: x=self.se(self.triplet(x))
        return self.expand(x)
