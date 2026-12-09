import torch
import torch.nn as nn
import torch.nn.functional as F
from da_utilities import aToBSheduler

# ======================================================================================
# G_f: Feature Extractor (U-Net Encoder)
# Takes a full image and produces a feature map and skip connections.
# Adapted from your ImprovedTumorModel.
# ======================================================================================
class UnetEncoder(nn.Module):
    """The encoder part of a U-Net, serving as the feature extractor (G_f)."""
    def __init__(self):
        super(UnetEncoder, self).__init__()
        # Encoder path from ImprovedTumorModel
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.dropout = nn.Dropout2d(0.3)

        # ASPP block from ImprovedTumorModel
        self.aspp_blocks = nn.ModuleList([
            nn.Conv2d(256, 256, kernel_size=3, padding=d, dilation=d)
            for d in [1, 3, 6, 9]
        ])



    def forward(self, x):
        # Encoder
        x1 = F.relu(self.bn1(self.conv1(x)))  # x1 = [B, 64, 320, 320]
        skip1 = x1.clone()
        x1_pooled = F.max_pool2d(x1, 2) # x1_pooled = [B, 64, 160, 160]
        x1_pooled = self.dropout(x1_pooled)

        x2 = F.relu(self.bn2(self.conv2(x1_pooled))) # x2 = [B, 128, 160, 160]
        skip2 = x2.clone()
        x2_pooled = F.max_pool2d(x2, 2) # x2_pooled = [B, 128, 80, 80]
        x2_pooled = self.dropout(x2_pooled)

        x3 = F.relu(self.bn3(self.conv3(x2_pooled))) # x3 = [B, 256, 80, 80]

        # ASPP on features
        # output_0 = [B, 256, 80, 80]
        # output_1 = [B, 256, 80, 80]
        # output_2 = [B, 256, 80, 80]
        # output_3 = [B, 256, 80, 80]
        aspp_outputs = [F.relu(block(x3)) for block in self.aspp_blocks]
        aspp_out = torch.cat(aspp_outputs, dim=1) # aspp_out = [B, 1024, 80, 80]

        # Combine conv3 output with a portion of ASPP output
        # bottleneck = [B, 512, 80, 80]
        bottleneck = torch.cat([x3, aspp_out[:, :256, :, :]], dim=1)
        
        return bottleneck, skip1, skip2

# ======================================================================================
# G_y: Segmentation Network (U-Net Decoder)
# Takes a feature map and skip connections to produce a 3-channel heatmap.
# Adapted from your ImprovedTumorModel.
# ======================================================================================
class UnetDecoder(nn.Module):
    """The decoder part of a U-Net, serving as the segmentation network (G_y)."""
    def __init__(self, n_classes=3):
        super(UnetDecoder, self).__init__()
        # Decoder path from ImprovedTumorModel
        self.up1 = nn.Conv2d(512, 512, kernel_size=3, padding=1) # 256 from conv3 + 256 from ASPP
        self.bn_up1 = nn.BatchNorm2d(512)
        
        self.up2 = nn.Conv2d(512 + 128, 128, kernel_size=3, padding=1) # 512 from up1 + 128 from skip2
        self.bn_up2 = nn.BatchNorm2d(128)
        
        self.up3 = nn.Conv2d(128 + 64, 64, kernel_size=3, padding=1) # 128 from up2 + 64 from skip1
        self.bn_up3 = nn.BatchNorm2d(64)
        self.dropout = nn.Dropout2d(0.3)

        # CRITICAL CHANGE: Final layer now outputs 3 channels instead of 2
        self.final = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, bottleneck, skip1, skip2):
        # skip1 = [B, 64, 160, 160]
        # skip2 = [B, 128, 80, 80]
        # bottleneck = [B, 512, 80, 80]
        
        # First decoder block
        x_up1 = F.relu(self.bn_up1(self.up1(bottleneck)))  # [B, 512, 80, 80]

        # First upsampling
        x_up2 = F.interpolate(x_up1, scale_factor=2, mode='bilinear', align_corners=False) # [B, 512, 160, 160]
        x_up2 = torch.cat([x_up2, skip2], dim=1) # [B, 512+128=640, 160, 160]
        x_up2 = F.relu(self.bn_up2(self.up2(x_up2))) # [B, 128, 160, 160]
        x_up2 = self.dropout(x_up2)

        # Second upsampling
        x_up3 = F.interpolate(
            x_up2, scale_factor=2, mode='bilinear', align_corners=False) # [B, 128, 320, 320]
        x_up3 = torch.cat([x_up3, skip1], dim=1) # [B, 128+64=192, 320, 320]
        x_up3 = F.relu(self.bn_up3(self.up3(x_up3))) # [B, 64, 320, 320]

        # Final 1x1 convolution
        output = self.final(x_up3)  # [B, 3, 320, 320]
        return torch.sigmoid(output)

# ======================================================================================
# G_c: Coarse Separator
# A small FCN to make coarse predictions for the two known cell types.
# ======================================================================================
class CoarseSeparator(nn.Module):
    """A small FCN to act as the coarse separator (G_c), with upsampling."""
    def __init__(self, in_channels=512, num_classes=2):
        super(CoarseSeparator, self).__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels, 256, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(256)
        
        self.conv2 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        # Upsampling layers to restore resolution
        # These are simplified and don't use skip connections like the main decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.bn_up1 = nn.BatchNorm2d(64)
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.bn_up2 = nn.BatchNorm2d(32)

        # Final layer to produce the heatmap
        self.final = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x): # x = [B, 512, 80, 80]
        # Convolutional blocks
        x = F.relu(self.bn1(self.conv1(x)))  # x = [B, 256, 80, 80]
        x = F.relu(self.bn2(self.conv2(x)))  # x = [B, 128, 80, 80]

        # Upsampling blocks
        x = F.relu(self.bn_up1(self.up1(x)))  # x = [B, 64, 160, 160]
        x = F.relu(self.bn_up2(self.up2(x)))  # x = [B, 32, 320, 320]

        # Final prediction
        x = self.final(x)  # x = [B, 2, 320, 320]
        return torch.sigmoid(x)

# ======================================================================================
# G_b: Fine Separator / Weight Map Generator
# A small FCN to predict the pixel-wise "unknown-ness" probability.
# ======================================================================================


class FineSeparator(nn.Module):
    """A small FCN to act as the fine-grained separator (G_b)."""

    def __init__(self, in_channels=512):
        super(FineSeparator, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 256, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(256)
        self.conv2 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        # Additional conv layers after upsampling
        self.conv_up1 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.bn_up1 = nn.BatchNorm2d(64)
        self.conv_up2 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.bn_up2 = nn.BatchNorm2d(32)

        self.final = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):  # x = [B, 512, 80, 80]
        # Convolutional blocks
        x = F.relu(self.bn1(self.conv1(x)))  # [B, 256, 80, 80]
        x = F.relu(self.bn2(self.conv2(x)))  # [B, 128, 80, 80]

        # First upsampling with interpolation
        x = F.interpolate(x, scale_factor=2, mode='bilinear',align_corners=False)  # [B, 128, 160, 160]
        x = F.relu(self.bn_up1(self.conv_up1(x)))  # [B, 64, 160, 160]

        # Second upsampling with interpolation
        x = F.interpolate(x, scale_factor=2, mode='bilinear',align_corners=False)  # [B, 64, 320, 320]
        x = F.relu(self.bn_up2(self.conv_up2(x)))  # [B, 32, 320, 320]

        # Final prediction
        x = self.final(x)  # [B, 1, 320, 320]
        return torch.sigmoid(x)  # Output a probability map

# ======================================================================================
# G_d: Domain Discriminator (and GRL infrastructure)
# A PatchGAN-style discriminator to distinguish source vs. target feature patches.
# Includes the necessary GRL classes from the original STA project.
# ======================================================================================


# The GradientReverseLayer only changes the gradient that flows back into the feature extractor G_f, and it doesn't touch the discriminator G_d at all. 
class GradientReverseLayer(torch.autograd.Function):
    """This is core of Gradient Reversal Layer(GRL)"""
    @staticmethod
    def forward(ctx, coeff, input):
        ctx.coeff = coeff # this saves lambda for backward 
        # just store lambda
        return input

    # reverses the gradient (multiplies by -lambda) in the backward pass
    @staticmethod
    def backward(ctx, grad_outputs):
        coeff = ctx.coeff
        # reverses the gradient during backprop
        return None, -coeff * grad_outputs

class GradientReverseModule(nn.Module):
    """Wrapper for the GRL that includes the scheduling coefficient."""
    def __init__(self, scheduler):
        super(GradientReverseModule, self).__init__()
        self.scheduler = scheduler
        self.global_step = 0.0
        self.coeff = 0.0
        self.grl = GradientReverseLayer.apply

    def forward(self, x):
        self.coeff = self.scheduler(self.global_step)
        self.global_step += 1.0
        return self.grl(self.coeff, x)

class AdversarialNetwork(nn.Module):
    """Base adversarial network that incorporates the GRL."""
    def __init__(self):
        super(AdversarialNetwork, self).__init__()
        self.main = nn.Sequential()
        # The same scheduler from the original STA project
        self.grl = GradientReverseModule(lambda step: aToBSheduler(step, 0.0, 1.0, gamma=10, max_iter=10000))

    def forward(self, x):
        x = self.grl(x)
        for module in self.main.children():
            x = module(x)
        return x

class PatchDiscriminator(AdversarialNetwork):
    """A PatchGAN-style discriminator for domain adaptation (G_d)."""
    def __init__(self, in_channels=512):
        super(PatchDiscriminator, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Final layer reduces to a single value
            nn.Conv2d(64, 1, kernel_size=4, stride=1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, x):
        # The parent AdversarialNetwork's forward method is called,
        # which applies the GRL first, then runs self.main.
        return super().forward(x) 