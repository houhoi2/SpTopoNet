import math

import spconv.pytorch as spconv
import torch
from torch import nn

from .blocks import GDBlock


class PatchAttention(spconv.SparseModule):


    def __init__(self, channel, in_spatial_size, att_spatial_size=(11, 9, 8), indice_key='pa1'):
        super().__init__()

        self.max_attention_points = 512

        try:
            maxpool_num = math.log2(int(in_spatial_size[0]/att_spatial_size[0]))
            self.layers = nn.ModuleList()
            for i in range(int(maxpool_num)):
                self.layers.append(
                    spconv.SparseMaxPool3d((2, 2, 4), stride=(2, 2, 4),
                                         indice_key=indice_key+str(i))
                )


            num_heads = max(1, min(4, channel // 32))
            self.multihead_attn = nn.MultiheadAttention(
                embed_dim=channel,
                num_heads=num_heads,
                dropout=0.1,
                batch_first=False
            )


            self.inver_layer = nn.ModuleList()
            for i in range(int(maxpool_num)):
                self.inver_layer.append(
                    spconv.SparseInverseConv3d(
                        channel, channel, (2, 2, 4),
                        indice_key=indice_key+str(int(maxpool_num-1)-i),
                        bias=False
                    )
                )

            self.conv = spconv.SubMConv3d(channel, channel, 1, stride=1, bias=False)


            self.residual_enhancer = nn.Sequential(
                nn.Linear(channel, channel),
                nn.LayerNorm(channel),
                nn.ReLU()
            )

        except Exception:
            self.layers = nn.ModuleList()
            self.multihead_attn = None
            self.inver_layer = nn.ModuleList()
            self.conv = spconv.SubMConv3d(channel, channel, 1, stride=1, bias=False)
            self.residual_enhancer = nn.Identity()

    def _safe_attention_forward(self, features):

        N, C = features.shape

        if N > self.max_attention_points:

            indices = torch.randperm(N, device=features.device)[:self.max_attention_points]
            sampled_features = features[indices]


            sampled_features = sampled_features.unsqueeze(1)
            attn_output, attn_weights = self.multihead_attn(
                query=sampled_features,
                key=sampled_features,
                value=sampled_features
            )
            attn_output = attn_output.squeeze(1)


            output_features = features.clone()
            output_features[indices] = attn_output


            unsampled_indices = torch.ones(N, dtype=torch.bool, device=features.device)
            unsampled_indices.index_fill_(0, indices, False)
            unsampled_features = features[unsampled_indices]

            if len(unsampled_features) > 0:

                avg_enhancement = torch.mean(attn_output - sampled_features.squeeze(1), dim=0)
                output_features[unsampled_indices] += 0.3 * avg_enhancement

            return output_features
        else:
            x_features = features.unsqueeze(1)
            attn_output, _ = self.multihead_attn(
                query=x_features,
                key=x_features,
                value=x_features
            )
            return attn_output.squeeze(1)

    def forward(self, x):
        if x.features.size(0) == 0:
            return x

        try:
            identity = x.features


            for m in self.layers:
                x = m(x)


            if self.multihead_attn is not None and x.features.size(0) > 0:
                try:
                    attn_features = self._safe_attention_forward(x.features)
                    x = x.replace_feature(attn_features)
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        pass
                    else:
                        raise e


            for m in self.inver_layer:
                x = m(x)


            if x.features.size(0) == identity.size(0):
                enhanced_identity = self.residual_enhancer(identity)
                x = x.replace_feature(x.features + enhanced_identity)

            x = self.conv(x)
            return x

        except RuntimeError as e:
            if "out of memory" in str(e):
                return self.conv(x)
            else:
                raise e
        except Exception:
            return self.conv(x)


def post_act_block(in_channels, out_channels, kernel_size, indice_key=None, stride=1, padding=0,
                   conv_type='subm', norm_fn=None, algo=None, dilations=[1, 2, 3, 4], ad_channels=16):

    if conv_type == 'subm':
        conv = spconv.SubMConv3d(in_channels, out_channels, kernel_size, bias=False, indice_key=indice_key, algo=algo)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                   bias=False, indice_key=indice_key, algo=algo)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv3d(in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False, algo=algo)
    elif conv_type == 'gd':
        conv = GDBlock(in_channels, out_channels, kernel_size, stride, norm_fn, dilations=dilations,
                      indice_key=indice_key, bias=False, ad_channels=ad_channels)
    else:
        raise NotImplementedError

    m = spconv.SparseSequential(
        conv,
        norm_fn(out_channels),
        nn.ReLU(),
    )

    return m


class SparseBasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, indice_key=None, norm_fn=None):
        super(SparseBasicBlock, self).__init__()
        self.conv1 = spconv.SubMConv3d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False, indice_key=indice_key
        )
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv3d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False, indice_key=indice_key
        )
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x.features

        assert x.features.dim() == 2, 'x.features.dim()=%d' % x.features.dim()

        out = self.conv1(x)
        out = out.replace_feature(self.bn1(out.features))
        out = out.replace_feature(self.relu(out.features))

        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out.replace_feature(out.features + identity)
        out = out.replace_feature(self.relu(out.features))

        return out


class SparseUNetBackbone(nn.Module):


    def _build_encoder(self, input_channels, widths, norm_fn):
        c1, c2, c3, c4 = widths
        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, c1, 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(c1),
            nn.ReLU(),
        )

        block = post_act_block

        self.conv1 = spconv.SparseSequential(
            block(c1, c1, 3, norm_fn=norm_fn, padding=1, indice_key='subm1', conv_type='gd'),
        )

        self.conv2 = spconv.SparseSequential(
            block(c1, c2, 3, norm_fn=norm_fn, stride=[2, 2, 4], padding=1, indice_key='spconv2', conv_type='spconv'),
            block(c2, c2, 3, norm_fn=norm_fn, padding=1, indice_key='subm2', conv_type='gd', ad_channels=16),
        )
        self.pa2 = PatchAttention(c2, (176, 144, 2048), indice_key='pa2')

        self.conv3 = spconv.SparseSequential(
            block(c2, c3, 3, norm_fn=norm_fn, stride=[2, 2, 4], padding=1, indice_key='spconv3', conv_type='spconv'),
            block(c3, c3, 3, norm_fn=norm_fn, padding=1, indice_key='subm3', conv_type='gd', ad_channels=8),
        )
        self.pa3 = PatchAttention(c3, (88, 72, 512), indice_key='pa3')

        self.conv4 = spconv.SparseSequential(
            block(c3, c4, 3, norm_fn=norm_fn, stride=[2, 2, 4], padding=1, indice_key='spconv4', conv_type='spconv'),
            block(c4, c4, 3, norm_fn=norm_fn, padding=1, indice_key='subm4', conv_type='gd', ad_channels=0),
        )
        self.pa4 = PatchAttention(c4, (44, 36, 256), indice_key='pa4')

    def _build_decoder(self, widths, norm_fn):
        c1, c2, c3, c4 = widths
        block = post_act_block
        self.conv_up_t4 = SparseBasicBlock(c4, c4, indice_key='subm4', norm_fn=norm_fn)
        self.conv_up_m4 = block(2 * c4, c4, 3, norm_fn=norm_fn, padding=1, indice_key='subm4', conv_type='gd')
        self.inv_conv4 = block(c4, c3, 3, norm_fn=norm_fn, indice_key='spconv4', conv_type='inverseconv')

        self.conv_up_t3 = SparseBasicBlock(c3, c3, indice_key='subm3', norm_fn=norm_fn)
        self.conv_up_m3 = block(2 * c3, c3, 3, norm_fn=norm_fn, padding=1, indice_key='subm3', conv_type='gd')
        self.inv_conv3 = block(c3, c2, 3, norm_fn=norm_fn, indice_key='spconv3', conv_type='inverseconv')

        self.conv_up_t2 = SparseBasicBlock(c2, c2, indice_key='subm2', norm_fn=norm_fn)
        self.conv_up_m2 = block(2 * c2, c2, 3, norm_fn=norm_fn, padding=1, indice_key='subm2', conv_type='gd')
        self.inv_conv2 = block(c2, c1, 3, norm_fn=norm_fn, indice_key='spconv2', conv_type='inverseconv')

        self.conv_up_t1 = SparseBasicBlock(c1, c1, indice_key='subm1', norm_fn=norm_fn)
        self.conv_up_m1 = block(2 * c1, c1, 3, norm_fn=norm_fn, padding=1, indice_key='subm1', conv_type='gd')

        self.conv5 = spconv.SparseSequential(
            block(c1, c1, 3, norm_fn=norm_fn, padding=1, indice_key='subm1', conv_type='gd')
        )

    def UR_block_forward(self, x_lateral, x_bottom, conv_t, conv_m, conv_inv):
        x_trans = conv_t(x_lateral)
        x = x_trans
        x = x.replace_feature(torch.cat((x_bottom.features, x_trans.features), dim=1))
        x_m = conv_m(x)
        x = self.channel_reduction(x, x_m.features.shape[1])
        x = x.replace_feature(x_m.features + x.features)
        x = conv_inv(x)
        return x

    @staticmethod
    def channel_reduction(x, out_channels):
        features = x.features
        n, in_channels = features.shape
        assert (in_channels % out_channels == 0) and (in_channels >= out_channels)
        x = x.replace_feature(features.view(n, out_channels, -1).sum(dim=2))
        return x
