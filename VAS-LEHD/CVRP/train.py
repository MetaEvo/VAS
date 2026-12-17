import argparse
import logging
import os
import sys

ORIG_CWD = os.getcwd()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

def _resolve_path(p):
    if p is None:
        return None
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ORIG_CWD, p))
sys.path.insert(0, "..")

from utils.utils import create_logger, copy_all_src
from VRPTrainer import VRPTrainer as Trainer


DEFAULT_BASE_CHECKPOINT = os.path.normpath(os.path.join(BASE_DIR, "..", "..", "checkpoints", "lehd", "lehd_cvrp100_base.pt"))


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune VAS-LEHD on CVRP (Table A.11 defaults).")
    parser.add_argument("--data_path", type=str, required=True, help="Path to CVRP-100 training dataset (.txt or .pt).")
    parser.add_argument("--init_checkpoint", type=str, default=DEFAULT_BASE_CHECKPOINT,
                        help="Pretrained LEHD CVRP checkpoint for fine-tuning (paper: LEHD epoch-40).")
    parser.add_argument("--from_scratch", action="store_true",
                        help="Train from scratch instead of initializing from --init_checkpoint.")
    parser.add_argument("--resume_optimizer", action="store_true",
                        help="Resume optimizer/epoch state from --init_checkpoint.")
    parser.add_argument("--epochs", type=int, default=2, help="Number of fine-tuning epochs (paper: 2).")
    parser.add_argument("--train_episodes", type=int, default=1000000, help="Number of training instances.")
    parser.add_argument("--train_batch_size", type=int, default=1000, help="Training batch size (paper: 1000).")
    parser.add_argument("--lr", type=float, default=1e-6, help="Adam learning rate (paper: 1e-6).")
    parser.add_argument("--weight_decay", type=float, default=1e-6, help="Adam weight decay (paper: 1e-6).")
    parser.add_argument("--image_resolution", type=int, default=224, help="Field image resolution P (paper: 224).")
    parser.add_argument("--vision_backbone", type=str, default="microsoft/swin-tiny-patch4-window7-224",
                        help="HuggingFace model name or local path for frozen Swin-T backbone.")
    parser.add_argument("--no_local_scaling", action="store_true",
                        help="Disable local scaling augmentation during training (ablation).")
    parser.add_argument("--model_save_interval", type=int, default=1, help="Checkpoint save interval (epochs).")
    parser.add_argument("--cuda_device_num", type=int, default=0, help="CUDA device index.")
    parser.add_argument("--no_cuda", action="store_true", help="Disable CUDA and run on CPU.")
    parser.add_argument("--seed", type=int, default=22, help="Random seed.")
    parser.add_argument("--run_name", type=str, default="train_vas_lehd_cvrp", help="Experiment log directory suffix.")
    return parser.parse_args()


def main():
    args = parse_args()

    env_params = {
        "mode": "train",
        "data_path": _resolve_path(args.data_path),
        "sub_path": True,
    }
    model_params = {
        "mode": "train",
        "embedding_dim": 128,
        "sqrt_embedding_dim": 128 ** 0.5,
        "decoder_layer_num": 6,
        "qkv_dim": 16,
        "head_num": 8,
        "ff_hidden_dim": 512,
        "image_resolution": args.image_resolution,
        "vision_backbone": args.vision_backbone,
        "apply_coords_transform": not args.no_local_scaling,
    }
    optimizer_params = {
        "optimizer": {
            "lr": args.lr,
            "weight_decay": args.weight_decay,
        },
        "scheduler": {
            "milestones": [1001],
            "gamma": 0.97,
        },
    }
    trainer_params = {
        "use_cuda": not args.no_cuda,
        "cuda_device_num": args.cuda_device_num,
        "seed": args.seed,
        "epochs": args.epochs,
        "train_episodes": args.train_episodes,
        "train_batch_size": args.train_batch_size,
        "logging": {
            "model_save_interval": args.model_save_interval,
            "img_save_interval": 10000,
            "log_image_params_1": {"json_foldername": "log_image_style", "filename": "style_cvrp_100.json"},
            "log_image_params_2": {"json_foldername": "log_image_style", "filename": "style_loss_1.json"},
        },
        "model_load": {
            "enable": (not args.from_scratch) and (_resolve_path(args.init_checkpoint) is not None),
            "checkpoint_path": _resolve_path(args.init_checkpoint),
            "resume_optimizer": args.resume_optimizer,
        },
    }
    logger_params = {
        "log_file": {
            "desc": args.run_name,
            "filename": "log.txt",
        }
    }

    create_logger(**logger_params)
    logger = logging.getLogger("root")
    logger.info("env_params: %s", env_params)
    logger.info("model_params: %s", model_params)
    logger.info("optimizer_params: %s", optimizer_params)
    logger.info("trainer_params: %s", trainer_params)
    copy_all_src(os.path.dirname(os.path.abspath(__file__)))

    trainer = Trainer(
        env_params=env_params,
        model_params=model_params,
        optimizer_params=optimizer_params,
        trainer_params=trainer_params,
    )
    trainer.run()


if __name__ == "__main__":
    main()
