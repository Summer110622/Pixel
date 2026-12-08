import torch
from pixel import PixelConfig, PixelForCausalLM

def test_forward_loss():
    cfg = PixelConfig(hidden_size=48,num_hidden_layers=2,num_attention_heads=4,
                      intermediate_size=96,max_position_embeddings=12)
    model = PixelForCausalLM(cfg)
    x = torch.randint(0,256,(2,12,3)).float()
    out = model(pixel_values=x,labels=x)
    assert out.logits.shape == (2,12,3,256)
    assert out.loss.ndim == 0
