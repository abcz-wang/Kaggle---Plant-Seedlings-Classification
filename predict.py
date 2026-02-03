import torch
import pandas as pd
import json
import os
from models.basic_cnn import get_my_cnn
from dataset import get_dataloaders
# 注意：我们需要手动构建 test_loader，避免调用 get_dataloaders 重新扫描文件夹带来的风险
from dataset import KaggleTestDataset, data_transforms
from torch.utils.data import DataLoader

def predict():
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Using device: {device}")
	#加载训练时保存的类别映射
	if not os.path.exists('checkpoints/classes.json'):
		print("Error: 找不到 classes.json，请先运行 train.py")
		return
		
	with open('checkpoints/classes.json', 'r') as f:
		classes = json.load(f)
	print(f"Loaded {len(classes)} classes: {classes}")
	test_dataset = KaggleTestDataset('./data/test', data_transforms['val'])
	test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0) # Windows下num_workers设为0更安全
	# _,_, test_loader, classes = get_dataloaders('./data', batch_size=64)
	model = get_my_cnn(len(classes)).to(device)
	#加载训练好的权重,注意文件名是哪个
	checkpoint_path = 'checkpoints/best_basic_cnn.pth'
	state_dict = torch.load(checkpoint_path, map_location=device)
	model.load_state_dict(state_dict)
	model.eval()
	
	predictions = []
	file_names = []
	print("Starting prediction...")
	with torch.no_grad():
		for inputs, paths in test_loader:
			inputs = inputs.to(device)
			outputs = model(inputs)
			# 拿到预测类别的索引
			_, preds = torch.max(outputs, 1)
			predictions.extend(preds.cpu().numpy())
			file_names.extend(paths)
			
	#将数字索引转回类别名称
	predicted_labels = [classes[p] for p in predictions]
	
	# 生成 CSV
	df = pd.DataFrame({'file': file_names, 'species': predicted_labels})
	df.to_csv('submission_basic_cnn.csv', index=False)
	print("Submission generated!")

if __name__ == '__main__':
	predict()
