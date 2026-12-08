import argparse,torch
from pixel import PixelConfig,PixelForCausalLM,TextDataset,PixelTrainer,register_auto_classes
from pixel.trainer import training_args
p=argparse.ArgumentParser(); p.add_argument("--text",required=True); p.add_argument("--output_dir",default="./pixel-checkpoint"); p.add_argument("--block_size",type=int,default=256); p.add_argument("--hidden_size",type=int,default=384); p.add_argument("--layers",type=int,default=6); p.add_argument("--heads",type=int,default=6); p.add_argument("--batch_size",type=int,default=8); p.add_argument("--epochs",type=float,default=1); a=p.parse_args()
register_auto_classes(); c=PixelConfig(hidden_size=a.hidden_size,num_hidden_layers=a.layers,num_attention_heads=a.heads,intermediate_size=4*a.hidden_size,max_position_embeddings=a.block_size); m=PixelForCausalLM(c); ds=TextDataset(a.text,a.block_size)
ta=training_args(a.output_dir,per_device_train_batch_size=a.batch_size,num_train_epochs=a.epochs,bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported()); t=PixelTrainer(model=m,args=ta,train_dataset=ds); t.train(); t.save_model(a.output_dir)
