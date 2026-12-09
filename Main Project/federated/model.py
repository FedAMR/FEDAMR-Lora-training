import torch
import torch.nn as nn


class AMRNet(nn.Module):

    def __init__(
        self,
        input_size=2
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_size,
                32
            ),

            nn.ReLU(),

            nn.Linear(
                32,
                16
            ),

            nn.ReLU(),

            nn.Linear(
                16,
                2
            )
        )

    def forward(self, x):

        return self.network(x)