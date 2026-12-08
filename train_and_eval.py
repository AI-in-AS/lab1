import os
import copy
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import kagglehub

# Автоматическое скачивание датасета через kagglehub
print("Скачивание датасета")
dataset_path = kagglehub.dataset_download("jessicali9530/stanford-dogs-dataset")
print("Датасет скачан в:", dataset_path)

images_dir = os.path.join(dataset_path, "images", "Images")
if not os.path.exists(images_dir):
    images_dir = os.path.join(dataset_path, "Images")

CONFIG = {
    "seed": 42,
    "data_dir": images_dir,
    "output_dir": "./outputs",
    "img_size": 224,
    "batch_size": 32,
    "num_epochs": 15,             # Для полноценного схождения с нуля можно увеличить до 25-30
    "lr_adam": 1e-4,              # Оптимальный LR для fine-tuning ResNeXt-50
    "lr_radam": 1e-4,
    "num_workers": 0
}

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(CONFIG["seed"])
os.makedirs(CONFIG["output_dir"], exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {device}")


# Разбиение по 70:15:15
# Трансформации для ImageNet (стандарт для ResNeXt-50)
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(CONFIG["img_size"], scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(imagenet_mean, imagenet_std)
])

val_test_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(CONFIG["img_size"]),
    transforms.ToTensor(),
    transforms.Normalize(imagenet_mean, imagenet_std)
])

# Загружаем базовый датасет для получения индексов и меток
base_dataset = datasets.ImageFolder(root=CONFIG["data_dir"])
num_classes = len(base_dataset.classes)
targets = base_dataset.targets
indices = list(range(len(base_dataset)))

# Стратифицированное разбиение: 70% train, 30% temp (val + test)
train_idx, temp_idx, _, temp_targets = train_test_split(
    indices, targets, test_size=0.30, stratify=targets, random_state=CONFIG["seed"]
)

# Делим 30% пополам -> 15% val и 15% test
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50, stratify=temp_targets, random_state=CONFIG["seed"]
)

print(f"Всего классов: {num_classes}")
print(f"Размеры выборок -> Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

# Создаём независимые объекты датасетов с разными трансформациями
train_dataset = Subset(datasets.ImageFolder(CONFIG["data_dir"], transform=train_transforms), train_idx)
val_dataset = Subset(datasets.ImageFolder(CONFIG["data_dir"], transform=val_test_transforms), val_idx)
test_dataset = Subset(datasets.ImageFolder(CONFIG["data_dir"], transform=val_test_transforms), test_idx)

train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=CONFIG["num_workers"], pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=CONFIG["num_workers"], pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=CONFIG["num_workers"], pin_memory=True)

# Архитектура ResNeXt-50 (32x4d)
def build_resnext50(pretrained=True, num_classes=120):
    weights = models.ResNeXt50_32X4D_Weights.DEFAULT if pretrained else None
    model = models.resnext50_32x4d(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model.to(device)

# Обучение
def train_model(model, optimizer, scheduler, criterion, num_epochs, exp_name):
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_model_wts = copy.deepcopy(model.state_dict())
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        print(f"\n[{exp_name}] Эпоха {epoch+1}/{num_epochs}")
        
        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
                loader = train_loader
            else:
                model.eval()
                loader = val_loader

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in tqdm(loader, desc=phase, leave=False):
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == "train" and scheduler is not None:
                scheduler.step()

            epoch_loss = running_loss / len(loader.dataset)
            epoch_acc = (running_corrects.double() / len(loader.dataset)).item()

            history[f"{phase}_loss"].append(epoch_loss)
            history[f"{phase}_acc"].append(epoch_acc)
            print(f"{phase.upper()} Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

            if phase == "val" and epoch_acc > best_val_acc:
                best_val_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

    # Сохранение лучших весов и истории
    torch.save(best_model_wts, os.path.join(CONFIG["output_dir"], f"{exp_name}_best.pth"))
    with open(os.path.join(CONFIG["output_dir"], f"{exp_name}_history.json"), "w") as f:
        json.dump(history, f, indent=4)

    model.load_state_dict(best_model_wts)
    return model, history

# Оценка
def evaluate_test(model, exp_name):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    # Расчёт Macro и Weighted Precision / Recall
    p_macro, r_macro, _, _ = precision_recall_fscore_support(all_labels, all_preds, average="macro", zero_division=0)
    p_weighted, r_weighted, _, _ = precision_recall_fscore_support(all_labels, all_preds, average="weighted", zero_division=0)
    acc = np.mean(np.array(all_preds) == np.array(all_labels))

    metrics = {
        "Accuracy": round(float(acc), 4),
        "Precision (Macro)": round(float(p_macro), 4),
        "Recall (Macro)": round(float(r_macro), 4),
        "Precision (Weighted)": round(float(p_weighted), 4),
        "Recall (Weighted)": round(float(r_weighted), 4)
    }
    print(f"\n--- Результаты на TEST для {exp_name} ---")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    # Матрица ошибок
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, cmap="Blues", xticklabels=False, yticklabels=False)
    plt.title(f"Confusion Matrix - {exp_name}")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.savefig(os.path.join(CONFIG["output_dir"], f"{exp_name}_cm.png"), dpi=200, bbox_inches="tight")
    plt.close()

    return metrics

# Запуск экспериментов
criterion = nn.CrossEntropyLoss()
results_summary = {}
histories = {}

# --- ЭКСПЕРИМЕНТ 1А: Pretrained ResNeXt-50 + Adam ---
exp1a_name = "exp1a_pretrained_adam"
model_1a = build_resnext50(pretrained=True, num_classes=num_classes)
opt_1a = optim.Adam(model_1a.parameters(), lr=CONFIG["lr_adam"])
sched_1a = optim.lr_scheduler.StepLR(opt_1a, step_size=5, gamma=0.5)
model_1a, histories[exp1a_name] = train_model(model_1a, opt_1a, sched_1a, criterion, CONFIG["num_epochs"], exp1a_name)
results_summary[exp1a_name] = evaluate_test(model_1a, exp1a_name)

# --- ЭКСПЕРИМЕНТ 1Б: Pretrained ResNeXt-50 + RAdam (Вариант 10) ---
exp1b_name = "exp1b_pretrained_radam"
model_1b = build_resnext50(pretrained=True, num_classes=num_classes)
opt_1b = optim.RAdam(model_1b.parameters(), lr=CONFIG["lr_radam"])
sched_1b = optim.lr_scheduler.StepLR(opt_1b, step_size=5, gamma=0.5)
model_1b, histories[exp1b_name] = train_model(model_1b, opt_1b, sched_1b, criterion, CONFIG["num_epochs"], exp1b_name)
results_summary[exp1b_name] = evaluate_test(model_1b, exp1b_name)

# --- ЭКСПЕРИМЕНТ 2: Scratch (с нуля) ResNeXt-50 + Adam ---
exp2_name = "exp2_scratch_adam"
model_2 = build_resnext50(pretrained=False, num_classes=num_classes)
opt_2 = optim.Adam(model_2.parameters(), lr=CONFIG["lr_adam"])
sched_2 = optim.lr_scheduler.StepLR(opt_2, step_size=5, gamma=0.5)
model_2, histories[exp2_name] = train_model(model_2, opt_2, sched_2, criterion, CONFIG["num_epochs"], exp2_name)
results_summary[exp2_name] = evaluate_test(model_2, exp2_name)
with open(os.path.join(CONFIG["output_dir"], "summary_metrics.json"), "w") as f:
    json.dump(results_summary, f, indent=4)

# Графики
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

for name, hist in histories.items():
    axes[0].plot(hist["val_loss"], label=f"{name} (val)")
    axes[0].plot(hist["train_loss"], linestyle="--", alpha=0.6, label=f"{name} (train)")
    axes[1].plot(hist["val_acc"], label=f"{name} (val)")
    axes[1].plot(hist["train_acc"], linestyle="--", alpha=0.6, label=f"{name} (train)")

axes[0].set_title("Динамика функции потерь (Cross-Entropy Loss)")
axes[0].set_xlabel("Эпоха")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].set_title("Динамика точности (Accuracy)")
axes[1].set_xlabel("Эпоха")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True)

plt.savefig(os.path.join(CONFIG["output_dir"], "training_comparison.png"), dpi=200, bbox_inches="tight")
plt.close()
print("\nВсе эксперименты завершены! Результаты сохранены в папку ./outputs")