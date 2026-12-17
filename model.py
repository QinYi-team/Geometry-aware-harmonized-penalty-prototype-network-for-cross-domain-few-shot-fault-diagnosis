import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, use_pool=True, use_relu=True):
        super().__init__()
        self.use_pool = use_pool
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True) if use_relu else nn.Identity()
        if use_pool:
            self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        if self.use_pool:
            x = self.pool(x)
        return x
class InceptionModule(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.branch1x1 = ConvBlock(in_channels, 32, kernel_size=1, use_pool=False) 
        self.branch5x5_1 = ConvBlock(in_channels, 16, kernel_size=1, use_pool=False)
        self.branch5x5_2 = ConvBlock(16, 32, kernel_size=5, padding=4, dilation=2, use_pool=False)
        self.branch3x3dbl_1 = ConvBlock(in_channels, 16, kernel_size=1, use_pool=False)
        self.branch3x3dbl_2 = ConvBlock(16, 32, kernel_size=3, padding=2, dilation=2, use_pool=False)
        self.branch3x3dbl_3 = ConvBlock(32, 32, kernel_size=3, padding=4, dilation=4, use_pool=False)
        self.branch_pool = ConvBlock(in_channels, 32, kernel_size=1, use_pool=False)
    def forward(self, x):
        branch1x1 = self.branch1x1(x)
        branch5x5 = self.branch5x5_1(x)
        branch5x5 = self.branch5x5_2(branch5x5)
        branch3x3dbl = self.branch3x3dbl_1(x)
        branch3x3dbl = self.branch3x3dbl_2(branch3x3dbl)
        branch3x3dbl = self.branch3x3dbl_3(branch3x3dbl)
        branch_pool = F.avg_pool1d(x, kernel_size=3, stride=1, padding=1)
        branch_pool = self.branch_pool(branch_pool)
        outputs = [branch1x1, branch5x5, branch3x3dbl, branch_pool]
        return torch.cat(outputs, 1) 
class StiefelLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.reset_parameters()
    def reset_parameters(self):
        nn.init.orthogonal_(self.weight)
        nn.init.zeros_(self.bias)
    def forward(self, x):
        return F.linear(x, self.weight, self.bias)
class Manifold_mapping(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.stiefel_linear = StiefelLinear(in_features, out_features)
        self.A = nn.Parameter(torch.randn(out_features, out_features))
        self.alpha = nn.Parameter(torch.tensor(0.1)) 
        with torch.no_grad():
            self.make_skew_symmetric()
    def make_skew_symmetric(self):
        self.A.data = 0.5 * (self.A - self.A.t())
    def forward(self, x):        
        x = self.stiefel_linear(x)
        s = x.norm(dim=1, keepdim=True)
        self.make_skew_symmetric()       
        scaled_A = self.alpha * s.unsqueeze(-1) * self.A 
        rotation_mat = torch.matrix_exp(scaled_A)
        x = torch.bmm(x.unsqueeze(1), rotation_mat).squeeze(1)
        x = x / x.norm(dim=1, keepdim=True)
        return x
class CNN4Backbone(nn.Module):
    def __init__(self, channels=1, dim=12):
        super().__init__()
        self.conv1 = ConvBlock(channels, 64, kernel_size=16, stride=1, padding=3)
        self.conv2 = ConvBlock(64, 128, kernel_size=8, stride=1, padding=1)
        self.conv3 = ConvBlock(128, 128, kernel_size=3, stride=1, padding=2, dilation=2)
        self.inception1 = InceptionModule(128)
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        self.manifold_layer = nn.Sequential(
            Manifold_mapping(128, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.inception1(x)
        x = self.adaptive_pool(x)
        x = x.flatten(1)              
        return self.manifold_layer(x) 
class Feature_extractor(nn.Module):
    def __init__(self, channels, dim):
        super().__init__()
        self.features = CNN4Backbone(channels, dim)

    def forward(self, x):
        return self.features(x)