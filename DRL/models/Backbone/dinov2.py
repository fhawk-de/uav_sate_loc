"""
DINOv2 Backbone for DRL Project
Supports DINOv2-S, DINOv2-B, DINOv2-L, DINOv2-G variants
"""

import torch
import torch.nn as nn


class DINOv2Backbone(nn.Module):
    """
    DINOv2 Vision Transformer Backbone

    Args:
        model_name: Model variant ('dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14')
        pretrained: Whether to load pretrained weights
        img_size: Input image size (DINOv2 is flexible with image sizes)
        frozen: Whether to freeze backbone parameters
        output_layers: Which transformer blocks to output features from
    """

    def __init__(
        self,
        model_name='dinov2_vits14',
        pretrained=True,
        img_size=224,
        frozen=False,
        output_layers=None,
    ):
        super().__init__()

        self.model_name = model_name
        self.img_size = img_size
        self.frozen = frozen

        # Load DINOv2 model from torch.hub
        if pretrained:
            print(f"Loading pretrained {model_name} from torch.hub...")
            self.dinov2 = torch.hub.load('facebookresearch/dinov2', model_name)
        else:
            # Load architecture without weights
            self.dinov2 = torch.hub.load(
                'facebookresearch/dinov2',
                model_name,
                pretrained=False
            )

        # Get model dimensions
        self.embed_dim = self.dinov2.embed_dim
        self.num_heads = self.dinov2.num_heads
        self.patch_size = self.dinov2.patch_size

        # Handle img_size as either list [H, W] or int
        if isinstance(img_size, (list, tuple)):
            img_h, img_w = img_size[0], img_size[1]
            # DINOv2 expects square images
            assert img_h == img_w, f"DINOv2 requires square images, got {img_h}x{img_w}"
            self.img_size = img_h
        else:
            self.img_size = img_size

        # Calculate output feature map size
        self.num_patches_h = self.img_size // self.patch_size
        self.num_patches_w = self.img_size // self.patch_size

        # Default: output from last layer only
        if output_layers is None:
            self.output_layers = [len(self.dinov2.blocks) - 1]
        else:
            self.output_layers = output_layers

        # Freeze backbone if requested
        if frozen:
            self._freeze_backbone()

    def _freeze_backbone(self):
        """Freeze all backbone parameters"""
        for param in self.dinov2.parameters():
            param.requires_grad = False
        print(f"DINOv2 backbone frozen")

    def forward_features(self, x):
        """
        Extract features from multiple transformer blocks

        Args:
            x: Input tensor [B, C, H, W]

        Returns:
            List of feature tensors [B, C, H', W'] for each output layer
        """
        B = x.shape[0]

        # Patch embedding
        x = self.dinov2.prepare_tokens_with_masks(x)

        # Store features from specified layers
        features = []

        # Forward through transformer blocks
        for i, blk in enumerate(self.dinov2.blocks):
            x = blk(x)

            # Save features from output layers
            if i in self.output_layers:
                # Remove CLS token and reshape to spatial
                feat = x[:, 1:]  # [B, N, C]
                feat = feat.reshape(
                    B,
                    self.num_patches_h,
                    self.num_patches_w,
                    self.embed_dim
                )
                feat = feat.permute(0, 3, 1, 2)  # [B, C, H, W]
                features.append(feat)

        return features

    def forward(self, x):
        """Standard forward pass"""
        return self.forward_features(x)


def dinov2_vits14(pretrained=True, img_size=224, **kwargs):
    """DINOv2 with ViT-S/14 backbone"""
    model = DINOv2Backbone(
        model_name='dinov2_vits14',
        pretrained=pretrained,
        img_size=img_size,
        **kwargs
    )
    return model


def dinov2_vitb14(pretrained=True, img_size=224, **kwargs):
    """DINOv2 with ViT-B/14 backbone"""
    model = DINOv2Backbone(
        model_name='dinov2_vitb14',
        pretrained=pretrained,
        img_size=img_size,
        **kwargs
    )
    return model


def dinov2_vitl14(pretrained=True, img_size=224, **kwargs):
    """DINOv2 with ViT-L/14 backbone"""
    model = DINOv2Backbone(
        model_name='dinov2_vitl14',
        pretrained=pretrained,
        img_size=img_size,
        **kwargs
    )
    return model


def dinov2_vitg14(pretrained=True, img_size=224, **kwargs):
    """DINOv2 with ViT-G/14 backbone (largest model)"""
    model = DINOv2Backbone(
        model_name='dinov2_vitg14',
        pretrained=pretrained,
        img_size=img_size,
        **kwargs
    )
    return model


# Model dimensions for each variant
DINOV2_DIMS = {
    'dinov2_vits14': 384,   # Small
    'dinov2_vitb14': 768,   # Base
    'dinov2_vitl14': 1024,  # Large
    'dinov2_vitg14': 1536,  # Giant
}


if __name__ == '__main__':
    # Test DINOv2 backbone
    print("Testing DINOv2 Backbones...")

    # Test input
    x = torch.randn(2, 3, 224, 224)

    # Test DINOv2-S
    print("\n1. DINOv2-S/14:")
    model_s = dinov2_vits14(pretrained=False)
    feats_s = model_s(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shapes: {[f.shape for f in feats_s]}")
    print(f"   Embed dim: {model_s.embed_dim}")

    # Test DINOv2-B
    print("\n2. DINOv2-B/14:")
    model_b = dinov2_vitb14(pretrained=False)
    feats_b = model_b(x)
    print(f"   Output shapes: {[f.shape for f in feats_b]}")
    print(f"   Embed dim: {model_b.embed_dim}")

    # Test multi-layer output
    print("\n3. DINOv2-S with multi-layer output:")
    model_multi = dinov2_vits14(pretrained=False, output_layers=[3, 7, 11])
    feats_multi = model_multi(x)
    print(f"   Output shapes: {[f.shape for f in feats_multi]}")

    print("\nAll tests passed!")
