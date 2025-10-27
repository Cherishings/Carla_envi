import torch
import segmentation_models_pytorch as smp

# 选择模型架构（根据你实际使用的换）
# model = smp.MAnet(encoder_name="mit_b2", encoder_weights="imagenet", in_channels=3, classes=7)
model = smp.MAnet(encoder_name="mit_b2", encoder_weights="imagenet", in_channels=3, classes=7)

# 设为 eval 模式，防止 BN 层出错
model.eval()

# 生成一个模拟输入张量：batch_size=1, channels=3, height=224, width=224
dummy_input = torch.randn(1, 3, 224, 224)

# 提取 encoder 输出
with torch.no_grad():
    features = model.encoder(dummy_input)

# 打印每层 feature 的 shape
print("✅ Feature outputs from encoder:")
for i, feat in enumerate(features):
    print(f"Feature[{i}]: shape = {feat.shape}")

import torch
import segmentation_models_pytorch as smp

# 替换为你要测试的 model
model = smp.Unet(
    encoder_name="mit_b2",
    encoder_weights="imagenet",
    in_channels=3,
    classes=7
)

model.eval()

dummy_input = torch.randn(1, 3, 224, 224)
features = model.encoder(dummy_input)

print("🧪 Feature outputs from encoder:")
for i, f in enumerate(features):
    print(f"Feature[{i}]: shape = {f.shape}")
    if f.shape[1] == 0:
        print(f"❌ ERROR: Feature[{i}] has 0 channels! Check your SMP or mmseg version.")