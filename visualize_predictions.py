import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import kagglehub

# 1. Путь к датасету и загрузка тестовой выборки (с тем же seed=42)
dataset_path = kagglehub.dataset_download("jessicali9530/stanford-dogs-dataset")
data_dir = os.path.join(dataset_path, "images", "Images")
if not os.path.exists(data_dir):
    data_dir = os.path.join(dataset_path, "Images")

imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

val_test_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(imagenet_mean, imagenet_std)
])

base_dataset = datasets.ImageFolder(root=data_dir)
class_names = [c.split("-", 1)[1].replace("_", " ") for c in base_dataset.classes]
targets = base_dataset.targets
indices = list(range(len(base_dataset)))

_, temp_idx, _, temp_targets = train_test_split(indices, targets, test_size=0.30, stratify=targets, random_state=42)
_, test_idx = train_test_split(temp_idx, test_size=0.50, stratify=temp_targets, random_state=42)

test_dataset = Subset(datasets.ImageFolder(data_dir, transform=val_test_transforms), test_idx)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 2. Загрузка обученной модели ResNeXt-50 + RAdam (Вариант 10)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnext50_32x4d(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load("./outputs/exp1b_pretrained_radam_best.pth", map_location=device, weights_only=True))
model = model.to(device)
model.eval()

# 3. Сбор 4 правильных и 4 ошибочных примеров с вероятностями
correct_samples = []
wrong_samples = []

def denormalize(tensor):
    img = tensor.cpu().clone()
    for t, m, s in zip(img, imagenet_mean, imagenet_std):
        t.mul_(s).add_(m)
    return torch.clamp(img, 0, 1).permute(1, 2, 0).numpy()

with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs.to(device))
        probs = torch.softmax(outputs, dim=1)
        confs, preds = torch.max(probs, 1)
        preds = preds.cpu()
        confs = confs.cpu()
        
        for img, true_lbl, pred_lbl, conf in zip(inputs, labels, preds, confs):
            conf_pct = conf.item() * 100
            if true_lbl == pred_lbl and len(correct_samples) < 4:
                correct_samples.append((denormalize(img), class_names[true_lbl], class_names[pred_lbl], conf_pct))
            elif true_lbl != pred_lbl and len(wrong_samples) < 4:
                wrong_samples.append((denormalize(img), class_names[true_lbl], class_names[pred_lbl], conf_pct))
        if len(correct_samples) == 4 and len(wrong_samples) == 4:
            break

# 4. Сохранение сетки 2x4
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for i, (img, t_name, p_name, conf_pct) in enumerate(correct_samples):
    axes[0, i].imshow(img)
    axes[0, i].set_title(f"Верно ({conf_pct:.1f}%):\n{p_name}", color="green", fontsize=10)
    axes[0, i].axis("off")

for i, (img, t_name, p_name, conf_pct) in enumerate(wrong_samples):
    axes[1, i].imshow(img)
    axes[1, i].set_title(f"Ошибка ({conf_pct:.1f}%):\nПредсказано: {p_name}\nИстина: {t_name}", color="red", fontsize=9)
    axes[1, i].axis("off")

plt.tight_layout()
plt.savefig("./outputs/predictions_examples.png", dpi=200)
plt.close()
print("Примеры сохранены в ./outputs/predictions_examples.png")