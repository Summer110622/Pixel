import torch
from torch.utils.data import Dataset
class TextDataset(Dataset):
    def __init__(self,source,block_size=256):
        if isinstance(source,str):
            try:
                with open(source,encoding="utf-8") as f: text=f.read()
            except (OSError,IsADirectoryError): text=source
        else: text=source.read()
        raw=list(text.encode("utf-8"))
        if len(raw)<6: raise ValueError("Need at least six UTF-8 bytes")
        self.data=torch.tensor(raw,dtype=torch.uint8); self.block_size=block_size; self.count=max(1,(len(raw)-1)//(block_size*3))
    def __len__(self): return self.count
    def __getitem__(self,i):
        n=self.block_size*3; start=i*n; chunk=self.data[start:start+n]
        if len(chunk)<n:
            need=n-len(chunk); chunk=torch.cat((chunk,self.data.repeat((need+len(self.data)-1)//len(self.data))[:need]))
        x=chunk.view(self.block_size,3).float(); return {"pixel_values":x,"labels":x.clone()}
class PixelDataCollator:
    def __call__(self,rows): return {k:torch.stack([r[k] for r in rows]) for k in rows[0]}
