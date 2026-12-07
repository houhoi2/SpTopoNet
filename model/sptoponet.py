from functools import partial

import torch
from torch import nn

from .blocks import GDBlock
from .backbone import SparseUNetBackbone
from .topology import SpatialConsistencyModule, TopologicalLearningModule, apply_by_cloud


class SpTopoNet(SparseUNetBackbone):


    def __init__(self, input_channels=4, scm_scale=0.2):
        super().__init__()
        widths = (12, 24, 48, 48)
        c1, c2, c3, c4 = widths
        norm = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        self._build_encoder(input_channels, widths, norm)
        self._build_decoder(widths, norm)

        self.tlm2 = TopologicalLearningModule(c2, 400, scm_scale)
        self.tlm3 = TopologicalLearningModule(c3, 300, scm_scale)

        TopologicalLearningModule(c4, 300, scm_scale)
        self.consistency = SpatialConsistencyModule(c1, scm_scale)
        self.head = nn.Sequential(nn.Linear(c1, 1), nn.Sigmoid())


        for module in self.modules():
            if isinstance(module, GDBlock):
                module.se = nn.Identity()

        with torch.random.fork_rng(devices=[]):
            self.tlm1 = TopologicalLearningModule(c1, 600, scm_scale)

    def forward(self, events):
        level1 = apply_by_cloud(self.conv1(self.conv_input(events)), self.tlm1, use_coordinates=True)
        level2 = apply_by_cloud(self.pa2(self.conv2(level1)), self.tlm2, use_coordinates=True)
        level3 = apply_by_cloud(self.pa3(self.conv3(level2)), self.tlm3, use_coordinates=True)
        level4 = self.pa4(self.conv4(level3))

        decoded4 = self.UR_block_forward(level4, level4, self.conv_up_t4, self.conv_up_m4, self.inv_conv4)
        decoded3 = self.UR_block_forward(level3, decoded4, self.conv_up_t3, self.conv_up_m3, self.inv_conv3)
        decoded2 = self.UR_block_forward(level2, decoded3, self.conv_up_t2, self.conv_up_m2, self.inv_conv2)
        decoded1 = self.UR_block_forward(level1, decoded2, self.conv_up_t1, self.conv_up_m1, self.conv5)
        decoded = apply_by_cloud(decoded1, self.consistency)

        probabilities = self.head(decoded.features)
        return probabilities, decoded.replace_feature(probabilities)
