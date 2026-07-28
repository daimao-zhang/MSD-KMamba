import torch
import torch.nn as nn
import torch.nn.functional as F

class MSDKMamba(nn.Module):
    def __init__(self, in_channels, num_classes, feature_scale=4):
        super(MSDKMamba, self).__init__()

        # Channel number of each encoder stage
        feature = [32, 64, 128, 256, 256]

        # Initial input convolution block
        self.inc = InConv(in_channels, feature[0])

        # Downsampling blocks for stage 3 and stage 4
        self.down3 = Down(feature[2], feature[3])  # Spatial resolution: 1/8
        self.down4 = Down(feature[3], feature[3])  # Spatial resolution: 1/16

        # Mamba-enhanced up blocks for deep decoder layers
        self.up1 = AttentionUpBlock_2(feature[4], feature[3], feature[2])  # Mamba-based upsampling block
        self.up2 = AttentionUpBlock_2(feature[3], feature[2], feature[1])

        # Light attention up blocks for shallow decoder layers
        self.up3 = AttentionUpBlock(feature[1], feature[1], feature[0])
        self.up4 = AttentionUpBlock(feature[0], feature[0], feature[0])
        # Final output convolution for segmentation logits
        self.outc = OutConv(feature[0], num_classes)
        self.silu = nn.SiLU()

        # Hyperparameter definition for HGCN_BLOCK initialization
        kernel_size = 3
        stride = 1
        conv_bias = False
        norm_op = nn.LayerNorm
        dropout_op = nn.Dropout3d
        layer_eps = 1e-6
        drop_path = 0
        order = 3

        # Instantiate hierarchical graph convolution blocks
        self.hsa_block_1 = nn.Sequential(HSA_BLOCK_2(nn.Conv3d, feature[0], feature[1], feature[1],
                                                       kernel_size, stride, conv_bias, nn.ReLU, {}, norm_op, {},
                                                       dropout_op, {},
                                                       layer_eps, drop_path, hgConvs=hgConv, order=order))
        self.hsa_block_2 = nn.Sequential(HSA_BLOCK_2(nn.Conv3d, feature[1], feature[2], feature[2],
                                                       kernel_size, stride, conv_bias, nn.ReLU, {}, norm_op, {},
                                                       dropout_op, {},
                                                       layer_eps, drop_path, hgConvs=hgConv, order=order))
        # Bidirectional window Mamba layers for global long-range dependency modeling
        self.mamba_1 = BKM(feature[3])
        self.mamba_2 = BKM(feature[3])

        # Multi-scale pooling layers to generate pyramid features from each encoder stage
        self.mpa_down1 = nn.MaxPool3d(kernel_size=16, stride=16)
        self.mpa_down2 = nn.MaxPool3d(kernel_size=8, stride=8)
        self.mpa_down3 = nn.MaxPool3d(kernel_size=4, stride=4)
        self.mpa_down4 = nn.MaxPool3d(kernel_size=2, stride=2)

        # 1×1 convolution to unify channel dimension of concatenated multi-scale pyramid features
        self.mpa_down5 = nn.Sequential(
            nn.Conv3d(in_channels=feature[1] + feature[2] + feature[3] + feature[0], out_channels=feature[3],
                      kernel_size=1, stride=1, padding=0),
            nn.BatchNorm3d(feature[3]),
            nn.ReLU(inplace=True))

        # Multi-path fusion module for pyramid features and deep Mamba features
        self.mpafusion = MpFusion(feature[3], feature[3], feature[3])
        self.relu = nn.ReLU(inplace=True)

        # Channel projection layers to align fused pyramid features with each encoder stage's channel count
        self.conv_layerx3 = nn.Sequential(
            nn.Conv3d(in_channels=feature[3], out_channels=feature[2], kernel_size=1, stride=1, padding=0),
            nn.BatchNorm3d(feature[2]),
            nn.ReLU(inplace=True))
        self.conv_layerx2 = nn.Sequential(
            nn.Conv3d(in_channels=feature[3], out_channels=feature[1], kernel_size=1, stride=1, padding=0),
            nn.BatchNorm3d(feature[1]),
            nn.ReLU(inplace=True))
        self.conv_layerx1 = nn.Sequential(
            nn.Conv3d(in_channels=feature[3], out_channels=feature[0], kernel_size=1, stride=1, padding=0),
            nn.BatchNorm3d(feature[0]),
            nn.ReLU(inplace=True))

        # 3D channel attention modules for feature recalibration
        self.channel_att3d_1 = c_att(feature[3])
        self.channel_att3d_2 = c_att(feature[3])

    def forward(self, x):
        # Debug visualization tool (torchsnooper)
        # with torchsnooper.snoop():
        x1 = self.inc(x)
        # Print intermediate feature shape for debugging
        # print("x1 shape:", x1.shape)      # torch.Size([1, 32, 128, 128, 128])
        x2 = self.hgcn_block_1(x1)  # Hierarchical Graph Convolution block 1
        x3 = self.hgcn_block_2(x2)
        x4 = self.down3(x3)
        x4 = self.silu(self.mamba_1(x4))  # Bi-window Mamba global modeling
        x5 = self.down4(x4)
        x5 = self.silu(self.mamba_2(x5))

        # Preserve raw encoder features for deep supervision loss calculation
        x1_s = x1
        x2_s = x2
        x3_s = x3
        x4_s = x4

        # Generate multi-scale pyramid features via max pooling
        mpa_x1 = self.mpa_down1(x1)
        mpa_x2 = self.mpa_down2(x2)
        mpa_x3 = self.mpa_down3(x3)
        mpa_x4 = self.mpa_down4(x4)
        # Concatenate all pyramid features along channel dimension
        mpa_x14 = torch.cat([mpa_x1, mpa_x2, mpa_x3, mpa_x4], dim=1)
        # Recalibrate concatenated pyramid features with channel attention
        mpa_x14 = self.channel_att3d_1(mpa_x14)
        # Unify channel dimension of multi-scale pyramid features
        mpa_x14 = self.mpa_down5(mpa_x14)

        # Recalibrate deepest Mamba feature with channel attention
        x5_1 = self.channel_att3d_2(x5)
        # Fuse multi-scale pyramid features and deep Mamba features
        mpa_x14 = self.mpafusion(mpa_x14, x5_1)

        # Code reserved for BraTS dataset (input size: 128×128×128)
        # mpa_x4_upsampled = F.interpolate(mpa_x14, size=(16, 16, 16), mode='trilinear', align_corners=False)
        # x4 = self.relu(mpa_x4_upsampled + x4)

        # mpa_x3_upsampled = self.conv_layerx3(mpa_x14)
        # mpa_x3_upsampled = F.interpolate(mpa_x3_upsampled, size=(32, 32, 32), mode='trilinear', align_corners=False)
        # x3 = self.relu(mpa_x3_upsampled + x3)

        # mpa_x2_upsampled = self.conv_layerx2(mpa_x14)
        # mpa_x2_upsampled = F.interpolate(mpa_x2_upsampled, size=(64, 64, 64), mode='trilinear', align_corners=False)
        # x2 = self.relu(mpa_x2_upsampled + x2)

        # mpa_x1_upsampled = self.conv_layerx1(mpa_x14)
        # mpa_x1_upsampled = F.interpolate(mpa_x1_upsampled, size=(128, 128, 128), mode='trilinear', align_corners=False)
        # x1 = self.relu(mpa_x1_upsampled + x1)

        # Hippocampus segmentation configuration (input volume size: 64×64×64)
        # Upsample fused pyramid feature to match x4 resolution and add residual connection
        mpa_x4_upsampled = F.interpolate(mpa_x14, size=(8, 8, 8), mode='trilinear', align_corners=False)
        x4 = self.relu(mpa_x4_upsampled + x4)

        # Project & upsample fused pyramid feature to match x3 resolution, add residual
        mpa_x3_upsampled = self.conv_layerx3(mpa_x14)
        mpa_x3_upsampled = F.interpolate(mpa_x3_upsampled, size=(16, 16, 16), mode='trilinear', align_corners=False)
        x3 = self.relu(mpa_x3_upsampled + x3)

        # Project & upsample fused pyramid feature to match x2 resolution, add residual
        mpa_x2_upsampled = self.conv_layerx2(mpa_x14)
        mpa_x2_upsampled = F.interpolate(mpa_x2_upsampled, size=(32, 32, 32), mode='trilinear', align_corners=False)
        x2 = self.relu(mpa_x2_upsampled + x2)

        # Project & upsample fused pyramid feature to match x1 resolution, add residual
        mpa_x1_upsampled = self.conv_layerx1(mpa_x14)
        mpa_x1_upsampled = F.interpolate(mpa_x1_upsampled, size=(64, 64, 64), mode='trilinear', align_corners=False)
        x1 = self.relu(mpa_x1_upsampled + x1)

        # First Mamba-enhanced decoder up block
        x = self.up1(x5, x4)  # Mamba integrated up block

        # Intermediate feature shape after up1: [1, 128, 16, 16, 16]
        x = self.up2(x, x3)  # Second Mamba integrated up block

        # Shallow attention up blocks
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Generate segmentation output logits
        x = self.outc(x)

        # Return segmentation logits, raw encoder features, pyramid-enhanced encoder features for deep supervision
        return x, [x1_s, x2_s, x3_s, x4_s], [x1, x2, x3, x4]
        # Alternative single output return line
        # return x


if __name__ == '__main__':
    # from fvcore.nn import FlopCountAnalysis

    # device = 'cuda:3'

    # # x = torch.rand(1, 2, 15, 320, 320).to(device)
    # # x = torch.rand(1, 4, 128, 128, 128).to(device)
    # x = torch.rand(1, 1, 64, 64, 64).to(device)
    # net = newtest_HGCNcpam1(in_channels=1, num_classes=2).to(device)
    # y = net(x)
    # flops = FlopCountAnalysis(net, x)
    # print('flops:', flops.total())
    # print("params: ", sum(p.numel() for p in net.parameters()))
    # print(y[0].shape)

    import torch
    import torch.nn as nn
    import time
    # import psutil
    from fvcore.nn import FlopCountAnalysis

    # ===================== Performance Acceleration Configuration =====================
    torch.backends.cudnn.benchmark = True  # Enable automatic optimal algorithm selection
    torch.backends.cudnn.enabled = True  # Enable cuDNN hardware acceleration

    # ===================== Device Initialization =====================
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ===================== Model & Input Tensor Initialization =====================
    # Standard BraTS input volume shape [B, C, H, W, D]
    # x = torch.randn(1, 4, 128, 128, 128).to(device)
    x = torch.randn(4, 1, 64, 64, 64).cuda()  # Small volume test input option

    # Initialize segmentation model (replace with your actual model definition)
    net = MSDKMamba(1, 2).to(device)
    net.eval()  # Switch to evaluation mode (disable dropout & batchnorm training behavior)

    # ===================== 1. Calculate Model FLOPs (Convert to GFLOPs) =====================
    flops_analysis = FlopCountAnalysis(net, x)
    flops_total = flops_analysis.total()  # Raw FLOP count (unit: operations)
    flops_g = flops_total / 1e9  # Convert to GFLOPs unit
    print(f'FLOPs: {flops_g:.2f} G')

    # ===================== 2. Calculate Inference Latency (ms) =====================
    # Warm-up forward passes to eliminate CUDA initialization overhead
    for _ in range(10):
        with torch.no_grad():
            _ = net(x)

    # Formal timing measurement (average over multiple runs for stable result)
    torch.cuda.synchronize()  # Wait for all CUDA stream tasks to complete
    start_time = time.time()

    # Run inference 100 times for average latency calculation (adjust run count as needed)
    num_runs = 100
    with torch.no_grad():
        for _ in range(num_runs):
            _ = net(x)

    torch.cuda.synchronize()  # Synchronize CUDA stream before recording end time
    end_time = time.time()

    # Compute average single inference latency (unit: milliseconds)
    inference_latency = (end_time - start_time) / num_runs * 1000
    print(f'Inference Latency: {inference_latency:.2f} ms')

    # ===================== 3. Calculate GPU Memory Usage During Inference (GB) =====================
    if torch.cuda.is_available():
        # Method 1: Get peak allocated GPU memory of current process (recommended)
        gpu_memory_bytes = torch.cuda.max_memory_allocated(device)
        gpu_memory_gb = gpu_memory_bytes / 1024 / 1024 / 1024
        print(f'GPU Memory (Inference): {gpu_memory_gb:.2f} GB')

        # Optional: Clear CUDA cache (only release temporary unused memory, no impact on results)
        torch.cuda.empty_cache()
    else:
        print("No available GPU detected, skip memory statistics")

    # ===================== 4. Calculate Total Model Parameters =====================
    params_total = sum(p.numel() for p in net.parameters())
    params_m = params_total / 1e6  # Convert parameter count to Mega unit
    print(f"Params: {params_m:.2f} M")
