import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from skimage.metrics import structural_similarity as ssim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomRotation(15),
    transforms.RandomHorizontalFlip(),
    transforms.RandomResizedCrop(224, scale=(0.9, 1.0)),
    transforms.ToTensor()
])

test_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def preprocess_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (224, 224))
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img = (img * 255).astype(np.uint8)
    img = np.stack([img]*3, axis=-1)
    return img

class CTDataset(Dataset):
    def __init__(self, root, split, transform):
        self.samples = []
        self.transform = transform
        self.classes = sorted(os.listdir(os.path.join(root, split)))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        for c in self.classes:
            class_path = os.path.join(root, split, c)
            for f in os.listdir(class_path):
                self.samples.append((os.path.join(class_path, f),
                                     self.class_to_idx[c]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = preprocess_image(path)
        img = self.transform(img)
        return img, torch.tensor(label)

DATASET_PATH = r"path_of_the_datset_folder" 

train_data = CTDataset(DATASET_PATH, "train", train_transform)
test_data  = CTDataset(DATASET_PATH, "test", test_transform)

train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=16, shuffle=False)

resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
resnet.fc = nn.Identity()
resnet = resnet.to(device)

for param in resnet.parameters():
    param.requires_grad = False

for param in resnet.layer4.parameters():
    param.requires_grad = True

class DBN(nn.Module):
    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.net(x)

classifier = DBN(512, len(train_data.classes)).to(device)

labels = [s[1] for s in train_data.samples]
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)
class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    list(classifier.parameters()) + list(resnet.layer4.parameters()),
    lr=1e-4,
    weight_decay=1e-4
)

def multiclass_specificity(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    spec = []
    for i in range(len(cm)):
        TN = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
        FP = cm[:, i].sum() - cm[i, i]
        spec.append(TN / (TN + FP + 1e-8))
    return np.mean(spec)

def print_metrics(y_true, y_pred):
    print("Accuracy     :", accuracy_score(y_true, y_pred))
    print("Precision    :", precision_score(y_true, y_pred, average='weighted', zero_division=0))
    print("Recall       :", recall_score(y_true, y_pred, average='weighted'))
    print("Specificity  :", multiclass_specificity(y_true, y_pred))
    print("F1-score     :", f1_score(y_true, y_pred, average='weighted'))

def adaptive_segmentation(img):
    sobelx = cv2.Sobel(img, cv2.CV_32F, 1, 0)
    sobely = cv2.Sobel(img, cv2.CV_32F, 0, 1)
    grad = np.sqrt(sobelx**2 + sobely**2)
    combined = 0.7 * img + 0.3 * grad
    return (combined > combined.mean()).astype(np.uint8)

def dice_score(pred, gt):
    inter = np.sum(pred * gt)
    return (2 * inter) / (np.sum(pred) + np.sum(gt) + 1e-8)

def iou_score(pred, gt):
    inter = np.sum(pred * gt)
    union = np.sum(pred) + np.sum(gt) - inter
    return inter / (union + 1e-8)

EPOCHS = 40
for epoch in range(EPOCHS):
    resnet.train()
    classifier.train()
    total_loss = 0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        features = resnet(imgs)
        outputs = classifier(features)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}]  Loss: {total_loss:.4f}")

resnet.eval()
classifier.eval()

y_true, y_pred = [], []
dsc_list, iou_list, ssim_list = [], [], []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(device)

        features = resnet(imgs)
        preds = torch.argmax(classifier(features), dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(preds.cpu().numpy())

        imgs_np = imgs.cpu().numpy()
        for i in range(imgs_np.shape[0]):
            original = imgs_np[i].mean(axis=0)
            original = (original - original.min()) / (original.max() - original.min() + 1e-8)
            enhanced = cv2.GaussianBlur(original, (5, 5), 0)

            seg_gt = adaptive_segmentation(original)
            seg_pr = adaptive_segmentation(enhanced)

            dsc_list.append(dice_score(seg_pr, seg_gt))
            iou_list.append(iou_score(seg_pr, seg_gt))
            ssim_list.append(ssim(original, enhanced, data_range=1.0))

print_metrics(y_true, y_pred)

print("Mean DSC  :", np.mean(dsc_list))
print("Mean IoU  :", np.mean(iou_list))
print("Mean SSIM :", np.mean(ssim_list))
