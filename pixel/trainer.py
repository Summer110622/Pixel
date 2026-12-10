from transformers import AutoConfig, AutoModelForCausalLM, Trainer, TrainingArguments

from .configuration_pixel import PixelConfig
from .data import PixelDataCollator
from .modeling_pixel import PixelForCausalLM


class PixelTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("data_collator", PixelDataCollator())
        kwargs.setdefault("remove_unused_columns", False)
        super().__init__(*args, **kwargs)


def register_auto_classes():
    """Register Pixel with Transformers in-process and for saved checkpoints."""
    try:
        AutoConfig.register(PixelConfig.model_type, PixelConfig)
    except ValueError:
        pass
    try:
        AutoModelForCausalLM.register(PixelConfig, PixelForCausalLM)
    except ValueError:
        pass
    PixelConfig.register_for_auto_class("AutoConfig")
    PixelForCausalLM.register_for_auto_class("AutoModelForCausalLM")


def training_args(output_dir, **kwargs):
    defaults = dict(
        output_dir=output_dir,
        per_device_train_batch_size=8,
        learning_rate=3e-4,
        num_train_epochs=1,
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=True,
    )
    defaults.update(kwargs)
    return TrainingArguments(**defaults)
