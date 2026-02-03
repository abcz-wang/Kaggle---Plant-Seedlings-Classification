import torch
import pandas as pd
import json
import os
from torch.utils.data import DataLoader
# 必须引入 KaggleTestDataset 和 data_transforms
from dataset import KaggleTestDataset, data_transforms 
from models.resnet_transfer import get_resnet_transfer

def predict():
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Using device: {device}")

	#检查并加载类别映射
	if not os.path.exists('checkpoints/classes.json'):
		print("Error: 找不到 classes.json，请先运行 train_resnet.py")
		return
		
	with open('checkpoints/classes.json', 'r') as f:
		classes = json.load(f)
	print(f"Loaded {len(classes)} classes from JSON.")

	#  构建 Test Loader 
	test_dataset = KaggleTestDataset('./data/test', data_transforms['val'])
	test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

	# 初始化模型
	# 需要与训练时的 backbone 保持一致
	backbone = 'resnet50'

	model = get_resnet_transfer(len(classes), fine_tune=False, backbone=backbone).to(device)
	
	#  加载权重
	checkpoint_path = f'checkpoints/{backbone}_best.pth'
	if not os.path.exists(checkpoint_path):
		# 如果用户换了 backbone，就自动找任意 *_best.pth
		cands = [
			os.path.join('checkpoints', f)
			for f in os.listdir('checkpoints')
			if f.endswith('_best.pth')
		]
		if len(cands) > 0:
			checkpoint_path = sorted(cands)[-1]
		if not os.path.exists(checkpoint_path):
			print(f"Error: 权重文件不存在，请先训练模型。期待文件：{f'checkpoints/{backbone}_best.pth'}")
			return

	model.load_state_dict(torch.load(checkpoint_path, map_location=device))
	print(f"Weights loaded successfully: {checkpoint_path}")

	model.eval()
	
	predictions = []
	file_names = []
	
	print("开始预测...")
	with torch.no_grad():
		for inputs, paths in test_loader:
			inputs = inputs.to(device)
			outputs = model(inputs)
			_, preds = torch.max(outputs, 1)
			
			predictions.extend(preds.cpu().numpy())
			file_names.extend(paths)
			
	# 生成 CSV
	predicted_labels = [classes[p] for p in predictions]
	
	df = pd.DataFrame({'file': file_names, 'species': predicted_labels})
	df.to_csv('submission_resnet.csv', index=False)
	print("ResNet 预测完成! 文件已生成: submission_resnet.csv")

if __name__ == '__main__':
	predict()