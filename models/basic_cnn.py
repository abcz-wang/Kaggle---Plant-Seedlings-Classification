import torch
import torch.nn as nn
import torch.nn.functional as F
#三层卷积的简单CNN
class BasicCNN(nn.Module):
	"""
    基于 VGG 风格设计的自定义卷积神经网络
    """
	def __init__(self, num_classes):
		super(BasicCNN,self).__init__()
		# 增加初始通道数到 64，提取更多底层特征
		self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
		self.bn1 = nn.BatchNorm2d(64)
		
		self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
		self.bn2 = nn.BatchNorm2d(128)
		
		self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
		self.bn3 = nn.BatchNorm2d(256)
		
		self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
		self.bn4 = nn.BatchNorm2d(512)
		
		self.pool = nn.MaxPool2d(2, 2)
		#不压缩成 1x1，而是保留 4x4 的空间网格，保留更多纹理特征
		self.avg_pool = nn.AdaptiveAvgPool2d((4, 4))		
		self.fc_in_features = 512 * 4 * 4
		
		self.fc1 = nn.Linear(self.fc_in_features, 512)
		self.bn_fc = nn.BatchNorm1d(512) # 给全连接层也加BN，加速收敛
		self.dropout = nn.Dropout(0.5)
		self.fc2 = nn.Linear(512, num_classes)

		self._initialize_weights()

	def forward(self, x):
		# Feature Extraction
		x = self.pool(F.relu(self.bn1(self.conv1(x))))
		x = self.pool(F.relu(self.bn2(self.conv2(x))))
		x = self.pool(F.relu(self.bn3(self.conv3(x))))
		x = self.pool(F.relu(self.bn4(self.conv4(x))))
		
		# Classifier
		x = self.avg_pool(x)
		x = x.flatten(1) # Flatten
		x = self.fc1(x)
		x = self.bn_fc(x) # BN 在 ReLU 之前或之后都可以
		x = F.relu(x)
		x = self.dropout(x)
		x = self.fc2(x)
		
		return x

	def _initialize_weights(self):
		# Kaiming 初始化：专为 ReLU 网络设计
		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
				if m.bias is not None:
					nn.init.constant_(m.bias, 0)
			elif isinstance(m, nn.BatchNorm2d):
				nn.init.constant_(m.weight, 1)
				nn.init.constant_(m.bias, 0)
			elif isinstance(m, nn.Linear):
				nn.init.normal_(m.weight, 0, 0.01)
				nn.init.constant_(m.bias, 0)

def get_my_cnn(num_classes):
	return BasicCNN(num_classes)
