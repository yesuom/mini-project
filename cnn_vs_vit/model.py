import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import convnext_base, ConvNeXt_Base_Weights, vit_b_16, ViT_B_16_Weights
import numpy as np
import random
from tqdm import tqdm
import swanlab

def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class VisionModel(nn.Module):
    def __init__(self, model_type, hidden_dim, out_dim, dropout, device):
        '''
        model_type: ['cnn', 'vit']
        out_dim: num of classes
        '''
        super().__init__()
        self.device = device
        self.model_type = model_type
        if model_type == 'cnn':
            self.backbone = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
            in_dim = self.backbone.classifier[-1].in_features
            self.backbone.classifier[-1] = nn.Identity()

        elif model_type == 'vit':
            self.backbone = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
            in_dim = self.backbone.heads.head.in_features
            self.backbone.heads.head = nn.Identity()
        else:
            raise ValueError('please input cnn or vit')
        
        self.out_layer = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), 
            nn.ReLU(), 
            nn.Dropout(dropout), 
            nn.Linear(hidden_dim, out_dim)
        )
        # self.to(self.device)

    def forward(self, img):
        feat = self.backbone(img)
        out = self.out_layer(feat)
        return out
    
    @torch.no_grad()
    def predict(self, img):
        '''
        img: (N, C, H, W)
        out -> (N, num_cls)
        cls: (N,)'''
        self.eval()
        out = self.forward(img)
        cls = torch.argmax(out, dim=1)
        return cls


def train(model, trainset, valset, cfg, device, path=None):
    """
    cfg: a dictionary containing lr, weight_decay, batch_size, num_epochs, mode(True-微调整个模型, False-仅微调线性层)"""
    swanlab.init(
        project="cnn_vs_vit_on_flower102_ver2",
        experiment_name=f"{model.model_type}_{'LinearProbing' if not cfg['mode'] else 'FineTuning'}",
        config=cfg)
    if path is None:
        path = f"best_model_{model.model_type}_{'LinearProbing' if not cfg['mode'] else 'FineTuning'}.pth"

    if not cfg["mode"]:
        for param in model.backbone.parameters():
            param.requires_grad = False
    num_epochs = cfg["num_epochs"]
    criterion = nn.CrossEntropyLoss()
    params_train = [p for p in model.parameters() if p.requires_grad]

    optim = torch.optim.AdamW(params_train, cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler('cuda') # 混合精度训练

    train_dataloader = DataLoader(trainset, batch_size=cfg["batch_size"], shuffle=True)
    val_dataloader = DataLoader(valset, batch_size=cfg["batch_size"], shuffle=False)
    best_acc = 0
    for epoch in range(1, num_epochs+1):
        model.train()
        if not cfg["mode"]:
            model.backbone.eval()

        total_loss, total_correct, total_num = 0.0, 0, 0
        train_bar = tqdm(train_dataloader)
        for data, label in train_bar:
            data, label = data.to(device), label.to(device)

            with torch.amp.autocast('cuda'): # 混合精度训练
                out = model(data)
                loss = criterion(out, label)

            optim.zero_grad()
            # loss.backward()
            # optim.step()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()

            swanlab.log({"Train/Loss_iter": loss.item()})

            total_num += data.size(0)
            total_loss += loss.item() * data.size(0)
            prediction = torch.argmax(out, dim=1)
            total_correct += torch.sum(prediction==label).item()
            train_bar.set_description(f'Train Epoch: [{epoch}/{num_epochs}] Loss: {(total_loss/total_num):.4f} Acc: {(total_correct/total_num):.4f}')

        model.eval()
        total_val_loss, total_val_correct, total_val_num = 0.0, 0, 0
        val_bar = tqdm(val_dataloader)
        with torch.no_grad():
            for data, label in val_bar:
                data, label = data.to(device), label.to(device)
                with torch.amp.autocast('cuda'):
                    out = model(data)
                    loss = criterion(out, label)
                # out = model(data)
                # loss = criterion(out, label)
                total_val_num += data.size(0)
                total_val_loss += loss.item() * data.size(0)
                prediction = torch.argmax(out, dim=1)
                total_val_correct += torch.sum(prediction==label).item()
                val_bar.set_description(f'Val Epoch: [{epoch}/{num_epochs}] Loss: {(total_val_loss/total_val_num):.4f} Acc: {(total_val_correct/total_val_num):.4f}')
        val_acc = total_val_correct/total_val_num
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), path)
        
        swanlab.log({
            "Train/Loss": total_loss/total_num,
            "Train/Accuracy": total_correct/total_num,
            "Validation/Loss": total_val_loss/total_val_num,
            "Validation/Accuracy": total_val_correct/total_val_num,
            "Epoch": epoch
        })
    swanlab.finish()

@torch.no_grad()
def test(model, testset, cfg, device, path=None):
    """
    path: 要加载的模型权重路径
    """
    if path is not None:
        model.load_state_dict(torch.load(path))
        print(f"Loaded weights from {path}")
    
    model.to(device)
    model.eval()
    
    test_dataloader = DataLoader(testset, batch_size=cfg["batch_size"], shuffle=False)
    total_correct, total_num = 0, 0
    
    test_bar = tqdm(test_dataloader, desc="Testing")
    for data, label in test_bar:
        data, label = data.to(device), label.to(device)
        
        with torch.amp.autocast('cuda'):
            out = model(data)
            
        prediction = torch.argmax(out, dim=1)
        total_correct += torch.sum(prediction == label).item()
        total_num += data.size(0)
    
    acc = total_correct / total_num
    print(f"\nFinal Test Accuracy: {acc:.4f}")
    return acc
