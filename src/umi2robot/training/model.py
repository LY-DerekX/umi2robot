"""A reproducible visuomotor baseline; state-only ablation is separately trained."""
from __future__ import annotations

import torch
from torch import nn


class TrajectoryPolicy(nn.Module):
    def __init__(self, history=2, horizons=3, mode="vision", hidden=128, state_dim=None, hands=1):
        super().__init__()
        # One 10-d target block per hand; every wrist image goes through the same encoder.
        self.hands = int(hands)
        state_dim=state_dim or history*10*self.hands
        self.spec = dict(history=history, horizons=horizons, mode=mode, hidden=hidden,state_dim=state_dim,hands=self.hands)
        self.mode = mode
        if mode == "vision":
            self.encoder = nn.Sequential(nn.Conv2d(3,16,5,stride=2,padding=2), nn.ReLU(),
                                         nn.Conv2d(16,32,3,stride=2,padding=1), nn.ReLU(),
                                         nn.Conv2d(32,32,3,stride=2,padding=1), nn.ReLU(),
                                         nn.AdaptiveAvgPool2d((2,2)), nn.Flatten())
            visual_dim = history*self.hands*128
        elif mode == "state":
            visual_dim = 0
        else:
            raise ValueError("mode must be vision or state")
        self.head = nn.Sequential(nn.Linear(state_dim+visual_dim,hidden), nn.ReLU(),
                                  nn.Linear(hidden,hidden), nn.ReLU(), nn.Linear(hidden,horizons*10*self.hands))

    def forward(self, state, image=None):
        if self.mode == "vision":
            if image is None:
                raise ValueError("Vision model requires causal image history")
            if image.dim() == 5:                       # one-hand batches (b, t, c, h, w)
                image = image.unsqueeze(2)
            b,t,k,c,h,w = image.shape
            if k != self.hands:
                raise ValueError(f"Expected {self.hands} wrist image(s) per frame, got {k}")
            visual = self.encoder(image.reshape(b*t*k,c,h,w)).reshape(b,-1)
            state = torch.cat([state,visual],dim=1)
        return self.head(state).reshape(-1,self.spec["horizons"],10*self.hands)
