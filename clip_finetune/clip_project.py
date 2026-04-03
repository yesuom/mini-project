import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms
import math
import numpy as np
import os
import random
from PIL import Image
import json
import clip
from tqdm import tqdm


def dataset_sample(dir, num_cls, seed):
    """
    Read each subfolder under "dir" and number them.
    Randomly select "num_cls" subfolders.
    Loop through and read the images in these folders, and sequentially add (img_dir, cls_num) to the list.

    dir: Each subfolder contains "images" of a category.
    num_cls: The number of categories to be selected.
    return: 
        samples: like [("dir/img_path0.JPEG", 0), ("dir/img_path1.JPEG", 1), ....]
        idx_to_word: {0: "fish", 1: "dog", ....}
    """
    random.seed(seed)
    subfolders = [f for f in os.listdir(dir) if os.path.isdir(os.path.join(dir, f))]
    selected_dir = random.sample(subfolders, num_cls)
    samples = []
    for i, subfolder in enumerate(selected_dir):
        img_dir = os.path.join(dir, subfolder, "images")
        img_lst = [os.path.join(img_dir, f) for f in os.listdir(img_dir) if os.path.splitext(f)[1]==".JPEG"]
        samples = samples + list(zip(img_lst, [i]*len(img_lst)))
    with open('imagenet_class_index.json', 'r') as f:
        original_mapping = json.load(f)
        n_label_to_word = {item[1][0]: item[1][1] for item in original_mapping.items()}
        idx_to_word = {i: n_label_to_word[selected_dir[i]] for i in range(num_cls)}
    return samples, idx_to_word

def get_word_lst(idx_to_word):
    """
    from idx_to_word to word_lst which is sorted"""
    return [idx_to_word[i] for i in sorted(idx_to_word)]


class ImageNetDataset(Dataset):
    def __init__(self, dir, num_cls=50, transform=None, seed=42):
        super().__init__()
        self.dataset_lst, self.idx_to_word = dataset_sample(dir, num_cls, seed) # 取样n个类别的样本
        if transform == None: # 训练时用这个transform
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.9, 1.0), interpolation=transforms.InterpolationMode.BICUBIC), 
                # lambda img: img.convert("RGB")
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
            ])
        else:
            self.transform = transform

    
    def __len__(self):
        return len(self.dataset_lst)
    
    def __getitem__(self, idx):
        img_path = self.dataset_lst[idx][0]
        label = torch.tensor(self.dataset_lst[idx][1], dtype=torch.long)
        img = Image.open(img_path).convert("RGB")
        img_t = self.transform(img)
        return (img_t, label)
    

def get_similarity_no_loop(text_features, image_features):
    """
    Computes the pairwise cosine similarity between text and image feature vectors.

    Args:
        text_features (torch.Tensor): A tensor of shape (C, D).
        image_features (torch.Tensor): A tensor of shape (N, D).

    Returns:
        torch.Tensor: A similarity matrix of shape (C, N), where each entry (i, j)
        is the cosine similarity between text_features[i] and image_features[j].
    """
    dot_pro = torch.matmul(text_features, image_features.T)
    length1 = torch.norm(text_features, dim=1).unsqueeze(1)
    length2 = torch.norm(image_features, dim=1).unsqueeze(1)
    similarity = dot_pro / torch.matmul(length1, length2.T)

    return similarity


class CLIPModel(nn.Module):
    def __init__(self, hidden_dim, out_dim, dropout, word_lst, device):
        """
        load clip model, and add a linear layer to do classification
        
        """
        super().__init__()
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=device)
        self.outlayer = nn.Sequential(
            nn.Dropout(dropout), 
            nn.Linear(512, hidden_dim), 
            nn.ReLU(), 
            nn.Linear(hidden_dim, out_dim)
        )
        self.text_tokens = clip.tokenize(word_lst).to(device) # (C, 512)
        self.device = device

        
    def forward(self, img):
        img = img.to(self.device)
        img_features = self.clip_model.encode_image(img).float()
        img_out = self.outlayer(img_features) # (N, out_dim)
        word_out = self.outlayer(self.clip_model.encode_text(self.text_tokens).float()) # (C, out_dim)
        similarity = get_similarity_no_loop(word_out, img_out).T # (N, C)
        return similarity
    
    @torch.no_grad()
    def predict(self, img):
        """
        img: (N, C, H, W)
        return:
            cls_idx: 类别序号"""
        self.eval()
        cls_idx = torch.argmax(self.forward(img), dim=1) # (N)
        return cls_idx
    

def train(model, trainset, valset, cfg, device):
    """
    cfg: a dictionary containing lr, weight_decay, batch_size, num_epochs, mode(True-微调整个模型, False-仅微调线性层)"""
    if cfg["mode"] == False:
        for param in model.clip_model.parameters():
            param.requires_grad = False
    num_epochs = cfg["num_epochs"]
    criterion = nn.CrossEntropyLoss()
    params_train = [p for p in model.parameters() if p.requires_grad]

    optim = torch.optim.Adam(params_train, cfg["lr"], weight_decay=cfg["weight_decay"])
    train_dataloader = torch.utils.data.DataLoader(trainset, cfg["batch_size"], shuffle=True)
    val_dataloader = torch.utils.data.DataLoader(valset, cfg["batch_size"], shuffle=False)
    best_acc = 0
    for epoch in range(1, num_epochs+1):
        model.train()
        total_loss, total_correct, total_num = 0.0, 0, 0
        train_bar = tqdm(train_dataloader)
        for data, label in train_bar:
            data, label = data.to(device), label.to(device)
            out = model(data)
            loss = criterion(out, label)

            optim.zero_grad()
            loss.backward()
            optim.step()

            total_num += data.size(0)
            total_loss += loss.item() * data.size(0)
            prediction = torch.argmax(out, dim=1)
            total_correct += torch.sum(prediction==label).item()
            train_bar.set_description(f'Train Epoch: [{epoch}/{num_epochs}] Loss: {(total_loss/total_num):.4f} Acc: {(total_correct/total_num):.4f}')

        model.eval()
        total_loss, total_correct, total_num = 0.0, 0, 0
        val_bar = tqdm(val_dataloader)
        with torch.no_grad():
            for data, label in val_bar:
                data, label = data.to(device), label.to(device)
                out = model(data)
                loss = criterion(out, label)
                total_num += data.size(0)
                total_loss += loss.item() * data.size(0)
                prediction = torch.argmax(out, dim=1)
                total_correct += torch.sum(prediction==label).item()
                val_bar.set_description(f'Val Epoch: [{epoch}/{num_epochs}] Loss: {(total_loss/total_num):.4f} Acc: {(total_correct/total_num):.4f}')
        val_acc = total_correct/total_num
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")


