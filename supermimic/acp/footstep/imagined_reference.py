"""Proprioceptive adjustment to a six-sample LMM reference, shared by learning and playback."""

import torch
from torch import nn

from ..mdp import OBS_DIM
from ..robot import NUM_J

FILE = "reference_feedback.pt"


class ReferenceFeedback(nn.Module):
    def __init__(self, hist):
        super().__init__()
        self.hist = hist
        self.net = nn.Sequential(
            nn.Linear(hist * OBS_DIM + NUM_J, 128), nn.ELU(), nn.Linear(128, NUM_J)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, normalized_history, window):
        q = window[4]
        features = torch.cat((normalized_history.flatten(1), q[:, 0]), dim=-1)
        # A bounded constant offset over the forecast leaves within-window derivatives consistent.
        adjustment = 0.15 * self.net(features).tanh()[:, None]
        return (*window[:4], q + adjustment, window[5])
