import argparse,torch
from pixel import PixelForCausalLM,register_auto_classes
p=argparse.ArgumentParser(); p.add_argument("--model",required=True); p.add_argument("--prompt",default="Hello"); p.add_argument("--max_new_pixels",type=int,default=64); a=p.parse_args(); register_auto_classes()
m=PixelForCausalLM.from_pretrained(a.model).to("cuda" if torch.cuda.is_available() else "cpu"); print(m.generate_text(a.prompt,max_new_pixels=a.max_new_pixels))
