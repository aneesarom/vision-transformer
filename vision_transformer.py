import torch
from torch import nn
import numpy as np
from torchinfo import summary
from torchvision import models
from collections import OrderedDict

config = {
    "batch_size": 1,
    "image_size": 224,
    "patch_size": 16,
    "embedding_size": 768,
    "num_heads": 12,
    "dropout": 0.0,
    "num_hidden_blocks": 12,
    "num_classes": 1000
}
config["intermediate_size"] =  4 * config["embedding_size"]



class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.intermediate_size = config["intermediate_size"]
        self.embedding_size = config["embedding_size"]
        self.linear_1 = nn.Linear(self.embedding_size, self.intermediate_size)
        self.linear_2 = nn.Linear(self.intermediate_size, self.embedding_size)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(config["dropout"])

    def forward(self, x):
        x = self.dropout(self.gelu(self.linear_1(x)))
        x = self.dropout(self.linear_2(x))
        return x
    

class EncoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding_size = config["embedding_size"]
        self.ln_1 = nn.LayerNorm(self.embedding_size, eps=1e-06, elementwise_affine=True)
        self.ln_2 = nn.LayerNorm(self.embedding_size, eps=1e-06, elementwise_affine=True)
        self.attn = nn.MultiheadAttention(embed_dim=config["embedding_size"], num_heads=config["num_heads"], batch_first=True)
        self.mlp = MLP(config=config)
        self.dropout = nn.Dropout()
    
    def forward(self, x):
        x_norm_1 = self.ln_1(x)
        mha_output, mha_probs = self.attn(x_norm_1, x_norm_1, x_norm_1)
        mha_output = self.dropout(mha_output)
        mha_output = x + mha_output
        x_norm_2 = self.ln_2(mha_output)
        mlp_output = self.mlp(x_norm_2)
        return mlp_output + mha_output
    
class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_hidden_block = config["num_hidden_blocks"]
        self.blocks = nn.ModuleList([])
        self.num_patches = (config["image_size"]//config["patch_size"]) ** 2
        self.embedding_size = config["embedding_size"]
        self.pos_embedding  = nn.Parameter(torch.empty(1, self.num_patches+1, self.embedding_size).normal_(std=0.02))
        self.ln = nn.LayerNorm(self.embedding_size, eps=1e-06, elementwise_affine=True)
        self.layers = OrderedDict()
        self.dropout = nn.Dropout()
        for idx in range(self.num_hidden_block):
            self.layers[f"encoder_layer_{idx}"] = EncoderBlock(config=config)
        self.encoder_block = nn.Sequential(self.layers)

    def forward(self, x):
        x = x + self.pos_embedding 
        x = self.dropout(x)
        x = self.encoder_block(x)
        x = self.ln(x)
        return x
    
class VitClassification(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.image_size = config["image_size"]
        self.embedding_size = config["embedding_size"]
        self.patch_size = config["patch_size"]
        self.num_classes = config["num_classes"]
        self.conv_proj = nn.Conv2d(in_channels=3, out_channels=self.embedding_size, kernel_size=self.patch_size, stride=self.patch_size)
        self.class_token = nn.Parameter(torch.zeros(1, 1, self.embedding_size))
        self.encoder = Encoder(config=config)
        self.head = nn.Linear(in_features=self.embedding_size, out_features=self.num_classes)

    def forward(self, x):
        x = self.conv_proj(x).flatten(2).transpose(1, 2)
        batched_class_token = self.class_token.expand(x.shape[0], -1, -1)
        x = torch.cat([batched_class_token, x], dim=1)
        x = self.encoder(x)
        return self.head(x)
    
vit_small = VitClassification(config=config)
model_structure = summary(vit_small, 
        input_size=(config["batch_size"], 3, config["image_size"], config["image_size"]), 
        depth=6)

vit_b_16 = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
pretrained_dict = vit_b_16.state_dict()
model_dict = vit_small.state_dict()

def rename_keys(pretrained_dict):
    new_state_dict = {}
    for pd_key in pretrained_dict:
        new_key = pd_key
        # Replace or rename as needed
        new_key = new_key.replace('encoder.layers', 'encoder.encoder_block')
        new_key = new_key.replace('.mlp.0.', '.mlp.linear_1.')
        new_key = new_key.replace('.mlp.3.', '.mlp.linear_2.')
        new_key = new_key.replace('.self_attention.', '.attn.')
        new_key = new_key.replace('heads.head.', 'head.')
        new_state_dict[new_key] = pretrained_dict[pd_key]
    return new_state_dict

new_state_dict = rename_keys(pretrained_dict)

# Load into your model
vit_small.load_state_dict(new_state_dict, strict=True)

