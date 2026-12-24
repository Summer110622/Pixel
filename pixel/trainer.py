from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, Trainer, TrainingArguments

from .configuration_pixel import PixelConfig
from .data import PixelDataCollator
from .evaluation import score_bytes
from .modeling_pixel import PixelForCausalLM


class PixelTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        if len(args) < 3:
            kwargs.setdefault("data_collator", PixelDataCollator())
        super().__init__(*args, **kwargs)

    def evaluate_bytes(self, eval_dataset=None):
        """Exact byte-weighted metric, independent of Trainer's eval_loss."""
        if self.args.world_size != 1 or getattr(self.model, "hf_device_map", None):
            raise ValueError("evaluate_bytes requires a single-device, unsharded model")
        dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        if dataset is None:
            raise ValueError("evaluate_bytes requires an eval_dataset")
        loader = DataLoader(dataset, batch_size=self.args.per_device_eval_batch_size,
                            collate_fn=self.data_collator, shuffle=False)
        return score_bytes(self.model, loader)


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
