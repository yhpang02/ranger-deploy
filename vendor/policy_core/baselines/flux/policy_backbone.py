"""Visual backbones and positional embeddings for the FLUX policy."""

import math

import torch
import torch.nn as nn

from depth_anything.depth_anything_v2.dpt import DepthAnythingV2


class SinusoidalPosEmb(nn.Module):
    """Encode scalar timesteps using sine and cosine features."""
    def __init__(self, dim):

        super().__init__()
        self.dim = dim

    def forward(self, x):

        device = x.device
        half_dim = self.dim // 2

        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)

        emb = x[:, None] * emb[None, :]  # (batch, half_dim)

        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)  # (batch, dim)
        return emb


class LearnablePositionalEncoding(nn.Module):
    """Look up learned position embeddings for a token sequence."""
    def __init__(self, embed_dim, max_len=5000):

        super(LearnablePositionalEncoding, self).__init__()
        self.embed_dim = embed_dim
        self.max_len = max_len

        self.position_embedding = nn.Embedding(max_len, embed_dim)

    def forward(self, x):

        batch_size, seq_len, _ = x.shape

        position_ids = torch.arange(seq_len, dtype=torch.long, device=x.device)
        position_ids = torch.clamp(position_ids, 0, self.max_len - 1)

        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)  # (batch, seq_len)

        position_encoding = self.position_embedding(position_ids)  # (batch, seq_len, embed_dim)
        return position_encoding


class NavDP_RGBD_Backbone(nn.Module):
    """Fuse RGB history and depth patch tokens into policy memory."""
    def __init__(self,
                 image_size=224,
                 embed_size=512,
                 memory_size=8,
                 device='cuda:0'):
        super().__init__()
        self.device = device
        self.memory_size = memory_size
        self.image_size = image_size    # 224
        self.embed_size = embed_size

        model_configs = {'vits': {
            'encoder': 'vits',
            'features': 64,
            'out_channels': [48, 96, 192, 384]
        }}

        self.rgb_model = DepthAnythingV2(**model_configs['vits'])
        self.rgb_model = self.rgb_model.pretrained.float()
        self.rgb_model.eval()

        self.preprocess_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
        self.preprocess_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)

        self.depth_model = DepthAnythingV2(**model_configs['vits'])
        self.depth_model = self.depth_model.pretrained.float()
        self.depth_model.train()

        self.former_query = LearnablePositionalEncoding(384, self.memory_size * 16)

        self.former_pe = LearnablePositionalEncoding(384, (self.memory_size + 1) * 256)

        self.former_net = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(384, 8, batch_first=True),
            2
        )

        self.project_layer = nn.Linear(384, embed_size)

    def forward(self, images, depths):
        """Encode channel-last RGB and depth with optional history dimensions."""
        with torch.no_grad():

            model_device = next(self.rgb_model.parameters()).device

            if len(images.shape) == 4:

                tensor_images = torch.as_tensor(images, dtype=torch.float32, device=model_device).permute(0, 3, 1, 2)
                tensor_images = tensor_images.reshape(-1, 3, self.image_size, self.image_size)
                tensor_norm_images = (tensor_images - self.preprocess_mean.reshape(1, 3, 1, 1).to(model_device)) / \
                                     self.preprocess_std.reshape(1, 3, 1, 1).to(model_device)
                image_token = self.rgb_model.get_intermediate_layers(tensor_norm_images)[0]

            elif len(images.shape) == 5:

                tensor_images = torch.as_tensor(images, dtype=torch.float32, device=model_device).permute(0, 1, 4, 2, 3)
                # (batch, 8, 224, 224, 3) -> (batch, 8, 3, 224, 224)

                B, T, C, H, W = tensor_images.shape
                tensor_images = tensor_images.reshape(-1, 3, self.image_size, self.image_size)
                # (batch*8, 3, 224, 224)

                tensor_norm_images = (tensor_images - self.preprocess_mean.reshape(1, 3, 1, 1).to(model_device)) / \
                                     self.preprocess_std.reshape(1, 3, 1, 1).to(model_device)

                image_token = self.rgb_model.get_intermediate_layers(tensor_norm_images)[0]

                # The current encoder supplies 256 patch tokens per frame.

                image_token = image_token.reshape(B, T * 256, -1)
                # (batch, 8*256, 384) = (batch, 2048, 384)

            if len(depths.shape) == 4:

                tensor_depths = torch.as_tensor(depths, dtype=torch.float32, device=model_device).permute(0, 3, 1, 2)
                tensor_depths = tensor_depths.reshape(-1, 1, self.image_size, self.image_size)

                tensor_depths = torch.concat([tensor_depths, tensor_depths, tensor_depths], dim=1)
                depth_token = self.depth_model.get_intermediate_layers(tensor_depths)[0]

            elif len(depths.shape) == 5:

                tensor_depths = torch.as_tensor(depths, dtype=torch.float32, device=model_device).permute(0, 1, 4, 2, 3)
                # (batch, 8, 224, 224, 1) -> (batch, 8, 1, 224, 224)

                B, T, C, H, W = tensor_depths.shape
                tensor_depths = tensor_depths.reshape(-1, 1, self.image_size, self.image_size)

                tensor_depths = torch.concat([tensor_depths, tensor_depths, tensor_depths], dim=1)
                # (batch*8, 3, 224, 224)

                depth_token = self.depth_model.get_intermediate_layers(tensor_depths)[0]
                # (batch*8, 256, 384)

                depth_token = depth_token.reshape(B, T * 256, -1)
                # (batch, 8*256, 384) = (batch, 2048, 384)

            former_token = torch.concat((image_token, depth_token), dim=1)
            # (batch, 2048+2048, 384) = (batch, 4096, 384)

            former_token = former_token + self.former_pe(former_token)

            former_query = self.former_query(
                torch.zeros((image_token.shape[0], self.memory_size * 16, 384), device=model_device)
            )
            # Query: (batch, 128, 384)

            memory_token = self.former_net(former_query, former_token)

            #   Query: (batch, 128, 384)
            #   Key/Value: (batch, 4096, 384)

            memory_token = self.project_layer(memory_token)

            return memory_token  # (batch, 128, 384)


class NavDP_ImageGoal_Backbone(nn.Module):
    """Encode a six-channel image-goal input."""
    def __init__(self,
                 image_size=224,
                 embed_size=512,
                 device='cuda:0'):
        super().__init__()
        self.device = device
        self.image_size = image_size
        self.embed_size = embed_size

        model_configs = {'vits': {
            'encoder': 'vits',
            'features': 64,
            'out_channels': [48, 96, 192, 384]
        }}
        self.imagegoal_encoder = DepthAnythingV2(**model_configs['vits'])
        self.imagegoal_encoder = self.imagegoal_encoder.pretrained.float()

        self.imagegoal_encoder.patch_embed.proj = nn.Conv2d(
            in_channels=6,
            out_channels=self.imagegoal_encoder.patch_embed.proj.out_channels,
            kernel_size=self.imagegoal_encoder.patch_embed.proj.kernel_size,
            stride=self.imagegoal_encoder.patch_embed.proj.stride,
            padding=self.imagegoal_encoder.patch_embed.proj.padding
        )
        self.imagegoal_encoder.eval()

        self.project_layer = nn.Linear(384, embed_size)

    def forward(self, images):
        """Pool image-goal patch tokens into one embedding."""
        with torch.no_grad():
            assert len(images.shape) == 4  # (batch, H, W, C)

            model_device = next(self.imagegoal_encoder.parameters()).device

            tensor_images = torch.as_tensor(images, dtype=torch.float32, device=model_device).permute(0, 3, 1, 2)
            # (batch, 224, 224, 6) -> (batch, 6, 224, 224)

            image_token = self.imagegoal_encoder.get_intermediate_layers(tensor_images)[0]

            image_token = image_token.mean(dim=1)
            # (batch, 256, 384) -> (batch, 384)

            image_token = self.project_layer(image_token)
            # (batch, 384) -> (batch, 384/512)

            return image_token


class NavDP_PixelGoal_Backbone(nn.Module):
    """Encode a four-channel pixel-goal input."""
    def __init__(self,
                 image_size=224,
                 embed_size=512,
                 device='cuda:0'):
        super().__init__()
        self.device = device
        self.image_size = image_size
        self.embed_size = embed_size

        model_configs = {'vits': {
            'encoder': 'vits',
            'features': 64,
            'out_channels': [48, 96, 192, 384]
        }}
        self.pixelgoal_encoder = DepthAnythingV2(**model_configs['vits'])
        self.pixelgoal_encoder = self.pixelgoal_encoder.pretrained.float()

        self.pixelgoal_encoder.patch_embed.proj = nn.Conv2d(
            in_channels=4,
            out_channels=self.pixelgoal_encoder.patch_embed.proj.out_channels,
            kernel_size=self.pixelgoal_encoder.patch_embed.proj.kernel_size,
            stride=self.pixelgoal_encoder.patch_embed.proj.stride,
            padding=self.pixelgoal_encoder.patch_embed.proj.padding
        )
        self.pixelgoal_encoder.eval()

        self.project_layer = nn.Linear(384, embed_size)

    def forward(self, images):
        """Pool pixel-goal patch tokens into one embedding."""
        with torch.no_grad():
            assert len(images.shape) == 4  # (batch, H, W, C)

            model_device = next(self.pixelgoal_encoder.parameters()).device

            tensor_images = torch.as_tensor(images, dtype=torch.float32, device=model_device).permute(0, 3, 1, 2)
            # (batch, 224, 224, 4) -> (batch, 4, 224, 224)

            image_token = self.pixelgoal_encoder.get_intermediate_layers(tensor_images)[0].mean(dim=1)
            # (batch, 256, 384) -> (batch, 384)

            image_token = self.project_layer(image_token)

            return image_token


if __name__ == "__main__":
    backbone = NavDP_PixelGoal_Backbone()
    backbone = backbone.to("cuda:0")
    images = torch.rand(1, 224, 224, 4)
    print(backbone(images).shape)

    backbone = NavDP_ImageGoal_Backbone()
    backbone = backbone.to("cuda:0")
    images = torch.rand(1, 224, 224, 6)
    print(backbone(images).shape)
