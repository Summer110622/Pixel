from transformers import Trainer,TrainingArguments,AutoConfig,AutoModelForCausalLM
from .configuration_pixel import PixelConfig
from .modeling_pixel import PixelForCausalLM
from .data import PixelDataCollator
class PixelTrainer(Trainer):
    def __init__(self,*a,**kw): kw.setdefault("data_collator",PixelDataCollator()); super().__init__(*a,**kw)
def register_auto_classes():
    try: AutoConfig.register("pixel",PixelConfig)
    except ValueError: pass
    try: AutoModelForCausalLM.register(PixelConfig,PixelForCausalLM)
    except ValueError: pass
    PixelConfig.register_for_auto_class("AutoConfig"); PixelForCausalLM.register_for_auto_class("AutoModelForCausalLM")
def training_args(output_dir,**kw):
    d=dict(output_dir=output_dir,per_device_train_batch_size=8,learning_rate=3e-4,num_train_epochs=1,logging_steps=10,save_steps=500,report_to="none",remove_unused_columns=False); d.update(kw); return TrainingArguments(**d)
