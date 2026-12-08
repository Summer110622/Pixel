import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput
from .configuration_pixel import PixelConfig
class PixelPreTrainedModel(PreTrainedModel):
    config_class=PixelConfig; base_model_prefix="pixel"; main_input_name="pixel_values"
    def _init_weights(self,m):
        if isinstance(m,nn.Linear):
            nn.init.normal_(m.weight,mean=0,std=self.config.initializer_range)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m,nn.Embedding): nn.init.normal_(m.weight,mean=0,std=self.config.initializer_range)
        elif isinstance(m,nn.LayerNorm): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
class PixelBlock(nn.Module):
    def __init__(self,c):
        super().__init__(); h=c.hidden_size
        self.n1=nn.LayerNorm(h,eps=c.layer_norm_eps); self.attn=nn.MultiheadAttention(h,c.num_attention_heads,dropout=c.attention_dropout,batch_first=True)
        self.n2=nn.LayerNorm(h,eps=c.layer_norm_eps); self.mlp=nn.Sequential(nn.Linear(h,c.intermediate_size),nn.GELU(),nn.Linear(c.intermediate_size,h),nn.Dropout(c.hidden_dropout)); self.drop=nn.Dropout(c.hidden_dropout)
    def forward(self,x,mask):
        q=self.n1(x); a,_=self.attn(q,q,q,attn_mask=mask,need_weights=False); x=x+self.drop(a); return x+self.mlp(self.n2(x))
class PixelForCausalLM(PixelPreTrainedModel):
    def __init__(self,config):
        super().__init__(config); h=config.hidden_size
        self.input_projection=nn.Linear(3,h); self.position=nn.Embedding(config.max_position_embeddings,h)
        self.blocks=nn.ModuleList([PixelBlock(config) for _ in range(config.num_hidden_layers)]); self.norm=nn.LayerNorm(h,eps=config.layer_norm_eps)
        self.channel_heads=nn.ModuleList([nn.Linear(h,256) for _ in range(3)]); self.post_init()
    def forward(self,pixel_values=None,labels=None,**kwargs):
        if pixel_values is None or pixel_values.ndim!=3 or pixel_values.shape[-1]!=3: raise ValueError("pixel_values must be [B,T,3]")
        b,t,_=pixel_values.shape
        if t>self.config.max_position_embeddings: raise ValueError("Sequence exceeds context length")
        x=self.input_projection(pixel_values.float()/127.5-1)+self.position(torch.arange(t,device=pixel_values.device))[None]
        mask=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),diagonal=1)
        for block in self.blocks: x=block(x,mask)
        x=self.norm(x); logits=torch.stack([head(x) for head in self.channel_heads],dim=2); loss=None
        if labels is not None:
            if labels.shape!=pixel_values.shape: raise ValueError("labels must match pixel_values")
            loss=F.cross_entropy(logits[:,:-1].reshape(-1,256),labels[:,1:].long().reshape(-1))
        return CausalLMOutput(loss=loss,logits=logits)
    @torch.no_grad()
    def generate_pixels(self,pixel_values,max_new_pixels=64,temperature=0.8,top_k=40):
        self.eval(); out=pixel_values.unsqueeze(0) if pixel_values.ndim==2 else pixel_values
        for _ in range(max_new_pixels):
            scores=self(pixel_values=out[:,-self.config.max_position_embeddings:]).logits[:,-1]/max(temperature,1e-5)
            if top_k:
                threshold=scores.topk(min(top_k,256),dim=-1).values[...,-1,None]; scores=scores.masked_fill(scores<threshold,float("-inf"))
            nxt=torch.stack([torch.multinomial(torch.softmax(scores[:,c],-1),1).squeeze(-1) for c in range(3)],dim=-1).unsqueeze(1)
            out=torch.cat((out,nxt.to(out.dtype)),dim=1)
        return out
    @torch.no_grad()
    def generate_text(self,prompt,max_new_pixels=64,temperature=0.8,top_k=40):
        from .encoding import encode_text,decode_pixels
        prefix=encode_text(prompt).float().unsqueeze(0).to(next(self.parameters()).device)
        return decode_pixels(self.generate_pixels(prefix,max_new_pixels,temperature,top_k)[0],errors="replace")
