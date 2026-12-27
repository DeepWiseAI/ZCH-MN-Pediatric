import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import json
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix

import numpy as np
import logging
import matplotlib.pyplot as plt
import PIL
from PIL import Image
import argparse
import os
import csv
import random
import re
import seaborn as sns

from Datasets.skin_data import SkinDataset

# The seven backbones reported in the manuscript. TransMIL treats the images of a
# lesion as a bag of instances and therefore has its own entry point,
# test_transmil.py; it is intentionally not selectable here.
SUPPORTED_MODELS = [
    'resnet50', 'resnet101',
    'densenet121', 'densenet161',
    'efficientnet_b0', 'efficientnet_b1',
    'vit_b_16',
]

parser = argparse.ArgumentParser()
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--bs', type=int, default=32)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--fold', type=int, default=0)
parser.add_argument('--json_path', type=str, default='./ZCH_test.json')
parser.add_argument('--root_path', default='./ZCH-Data-test',
                help='root directory of data')
parser.add_argument('--seg_path', default='./ZCH-Data-test-seg',
                help='seg directory of data')
parser.add_argument('--which_model', type=str, default='resnet50', choices=SUPPORTED_MODELS,
                help='backbone to evaluate (TransMIL: run test_transmil.py instead)')
args = parser.parse_args()



def collate_fn(batch):
    images = []
    labels = []
    pat_ids = []
    img_paths = []
    for img, _, label, pat_id, img_path in batch: # here, 修改了 getitem 的返回值
        label = torch.tensor(label, dtype=torch.long)  # Convert labels to Tensor
        images.append(img)
        labels.append(label)
        pat_ids.append(pat_id)
        img_paths.append(img_path)
    images = torch.stack(images)  
    labels = torch.stack(labels)
    return images, '', labels, pat_ids, img_paths



# The four quantities reported in Table 6, always with MN (label 1) as the
# positive class: accuracy, F1, sensitivity (recall) and specificity TN/(TN+FP).
def binary_metrics(labels, preds):
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total = tp + tn + fp + fn
    return {
        'acc': (tp + tn) / total if total else 0.0,
        'f1': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
        'sen': tp / (tp + fn) if (tp + fn) else 0.0,
        'spec': tn / (tn + fp) if (tn + fp) else 0.0,
    }, cm


METRIC_COLUMNS = ['fold',
                  'lesion_acc', 'lesion_f1', 'lesion_sen', 'lesion_spec',
                  'pat_acc', 'pat_f1', 'pat_sen', 'pat_spec']


def format_metrics(metrics):
    return ', '.join(f'{name} {value:.4f}' for name, value in metrics.items())


def test(model, test_loader, args):
    # 在测试集上评估
    # 加载最佳模型权重，训练权重的位置保持不变
    best_model_path = f'ckpts_new_splites/{args.which_model}_best.pth'
    # map_location keeps the script usable on a CPU-only machine
    model.load_state_dict(torch.load(best_model_path, map_location=args.device))
    # model.eval()  
    model.eval().to(args.device)
    all_labels = []
    all_preds = []
    pat_pl = {}
    with torch.no_grad():
        for i, (inputs, _, labels, pat_id, img_paths) in enumerate(test_loader): # here, images, '', lesion_label, pat_id, full_path
            inputs = inputs.to(args.device)
            labels = labels.to(args.device)
            logits = model(inputs)
            max_prob = torch.argmax(logits, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(max_prob.cpu().numpy())


            for j in range(len(labels)):
                pat_id_j = pat_id[j]
                if pat_id_j not in pat_pl:
                    pat_pl[pat_id_j] = {'pred': [], 'label': []}
                pat_pl[pat_id_j]['pred'].append(max_prob[j].item())
                pat_pl[pat_id_j]['label'].append(labels[j].item())


    # Lesion-level metrics, i.e. the four quantities of Table 6
    lesion, cm = binary_metrics(all_labels, all_preds)
    print('Lesion-level ' + format_metrics(lesion))

    # here, 绘制并保存病灶级混淆矩阵
    save_cm_path = f'results_new_splits_open_ZCH_test/{args.which_model}'
    os.makedirs(save_cm_path, exist_ok=True)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(2), yticklabels=range(2), annot_kws={"size": 16})
    plt.xlabel('Predicted', fontsize=16)
    plt.ylabel('Label', fontsize=16)
    plt.title('Lesion-level Confusion Matrix', fontsize=16)
    # 设置坐标轴刻度的字体大小
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.tight_layout()  # 紧凑布局
    plt.savefig(os.path.join(save_cm_path, f'{args.which_model}_lesion_cm.png'))
    plt.close()



    # Patient-level metrics
    pat_labels = []
    pat_preds = []
    for pat_id in pat_pl:
        pat_labels.append(1 if any(pat_pl[pat_id]['label']) else 0)
        pat_preds.append(1 if any(pat_pl[pat_id]['pred']) else 0)
    
    # Patient-level metrics, after any-lesion-positive aggregation
    patient, pat_cm = binary_metrics(pat_labels, pat_preds)
    print('Patient-level ' + format_metrics(patient))

    
    # 绘制并保存病人级混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(pat_cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(2), yticklabels=range(2), annot_kws={"size": 16})
    plt.xlabel('Predicted', fontsize=16)
    plt.ylabel('Label', fontsize=16)
    plt.title('Patient-level Confusion Matrix', fontsize=16)
    # 设置坐标轴刻度的字体大小
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.tight_layout()  
    plt.savefig(os.path.join(save_cm_path, f'{args.which_model}_patient_cm.png'))
    plt.close()
    
    
    
    savepath = f'results_new_splits_open_ZCH_test/{args.which_model}/{args.which_model}_test_metrics.csv'
    file_exist = os.path.exists(savepath)
    print("savepath : ", savepath)
    if file_exist:
        # A CSV written before the nine-column layout cannot be appended to, or the
        # file ends up with rows of two different widths.
        with open(savepath, newline='') as f:
            header = next(csv.reader(f), [])
        if header != METRIC_COLUMNS:
            legacy = savepath.replace('.csv', '.legacy.csv')
            n = 1
            while os.path.exists(legacy):
                n += 1
                legacy = savepath.replace('.csv', f'.legacy{n}.csv')
            os.replace(savepath, legacy)
            print(f"WARNING: {savepath} used the older column layout and was moved to {legacy}")
            file_exist = False
    row = [args.fold]
    row += [round(lesion[name], 4) for name in ('acc', 'f1', 'sen', 'spec')]
    row += [round(patient[name], 4) for name in ('acc', 'f1', 'sen', 'spec')]
    with open(savepath, 'a', newline='') as f:
        csv_writer = csv.writer(f)
        if not file_exist:
            csv_writer.writerow(METRIC_COLUMNS)
        csv_writer.writerow(row)
    

    
def main(args):
    
    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


    # 加载测试集,here、新的测试集ZCH
    test_file_path = args.json_path #f'/mnt/LiverGroup/liuyy/nevi_classification/new_ZCH_test.json' # open source version
    test_dataset = SkinDataset(test_file_path, root_path=args.root_path, seg_path=args.seg_path, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=args.bs, shuffle=False, collate_fn=collate_fn)

    # 选择模型
    # Supported backbones: SUPPORTED_MODELS above (TransMIL: test_transmil.py)
    if args.which_model == 'densenet161':
        model = models.densenet161(weights=None).to(args.device)
        num_ftrs = model.classifier.in_features
        model.classifier = nn.Linear(num_ftrs, 2)  

    elif args.which_model == 'densenet121':
        model = models.densenet121(weights=None).to(args.device)
        num_ftrs = model.classifier.in_features
        model.classifier = nn.Linear(num_ftrs, 2)  

    elif args.which_model == 'resnet101':
        model = models.resnet101(weights=None).to(args.device)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 2)

    elif args.which_model == 'resnet50':
        model = models.resnet50(weights=None).to(args.device)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 2).to(args.device)

    elif args.which_model == 'efficientnet_b0': 
        model = models.efficientnet_b0(weights=None).to(args.device)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, 2)  

    elif args.which_model == 'efficientnet_b1': 
        model = models.efficientnet_b1(weights=None).to(args.device)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, 2)  

    elif args.which_model == 'vit_b_16':
        model = models.vit_b_16(weights=None).to(args.device)
        num_ftrs = model.heads.head.in_features
        model.heads.head = nn.Linear(num_ftrs, 2)  
    else:
        raise ValueError(f"Unsupported model type: {args.which_model!r}. "
                         f"Supported: {SUPPORTED_MODELS}. For TransMIL run test_transmil.py.")


    # 测试模型
    test(model, test_loader, args)

if __name__ == "__main__":
    args = parser.parse_args()
    main(args)
