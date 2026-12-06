"""Pretrained backbones (ImageNet) with a fresh classification head, via timm."""
import timm
import torch

BACKBONES = {"resnet18": "resnet18", "mobilenetv3": "mobilenetv3_large_100", "efficientnet_b0": "efficientnet_b0"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def make_model(name, num_classes, pretrained=True):
    return timm.create_model(BACKBONES[name], pretrained=pretrained, num_classes=num_classes)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    m = make_model(ck["backbone"], ck["num_classes"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck
