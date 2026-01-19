import timm
import torch.nn as nn

def create_model(model_name, num_classes, pretrained=True):
    """
    Creates a model using timm.
    
    Args:
        model_name (str): Name of the model architecture (e.g., 'resnet50', 'efficientnet_b0').
        num_classes (int): Number of output classes.
        pretrained (bool): Whether to load pretrained weights (ImageNet).
        
    Returns:
        nn.Module: The created model.
    """
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model
