import torch
import torch.nn as nn

class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        
        # --- ENCODER (Compressing the image to learn the structure) ---
        # Input: 1 channel (Boundary) -> Output: 32 channels
        self.enc1 = self.conv_block(1, 32)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = self.conv_block(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = self.conv_block(64, 128)
        self.pool3 = nn.MaxPool2d(2)
        
        # --- BOTTLENECK (The core "understanding" of the house) ---
        self.bottleneck = self.conv_block(128, 256)
        
        # --- DECODER (Expanding back to full size to draw the walls) ---
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = self.conv_block(256, 128) # 256 because of skip connection (128+128)
        
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(128, 64)
        
        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(64, 32)
        
        # --- FINAL OUTPUT ---
        # 3 output channels: Ext Walls, Int Walls, Doors
        self.final_conv = nn.Conv2d(32, 3, kernel_size=1)

    def conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Encoder passes
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        
        # Bottleneck
        b = self.bottleneck(self.pool3(e3))
        
        # Decoder passes with Skip Connections (concatenating e3, e2, e1)
        d3 = self.upconv3(b)
        d3 = torch.cat((d3, e3), dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.upconv2(d3)
        d2 = torch.cat((d2, e2), dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.upconv1(d2)
        d1 = torch.cat((d1, e1), dim=1)
        d1 = self.dec1(d1)
        
        # Note: We do NOT use Sigmoid here because we will use BCEWithLogitsLoss for better stability
        out = self.final_conv(d1)
        return out

# Quick test to ensure the model compiles
if __name__ == "__main__":
    model = UNet()
    dummy_input = torch.randn(1, 1, 256, 256) # Batch=1, Channel=1, 256x256
    output = model(dummy_input)
    print(f"Model compiled! Output shape: {output.shape}") 
    # Should be [1, 3, 256, 256]