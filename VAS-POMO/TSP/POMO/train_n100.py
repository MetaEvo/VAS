import argparse
import logging
import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
ORIG_CWD = os.getcwd()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _resolve_path(p):
    if p is None:
        return None
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ORIG_CWD, p))
os.chdir(BASE_DIR)
sys.path.insert(0, "..")
sys.path.insert(0, "../..")

from utils.utils import create_logger, copy_all_src
from TSPTrainer import TSPTrainer as Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train VAS-POMO on TSP")
    parser.add_argument("--problem_size", type=int, default=100)
    parser.add_argument("--pomo_size", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--train_episodes", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional pretrained checkpoint to resume/fine-tune")
    parser.add_argument("--cuda_device", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--log_desc", type=str, default="train_vas_pomo_tsp100")
    return parser.parse_args()


def main():
    args = parse_args()
    use_cuda = not args.cpu

    env_params = {
        "problem_size": args.problem_size,
        "pomo_size": args.pomo_size,
        "data_path": None,
    }
    model_params = {
        "embedding_dim": 128,
        "sqrt_embedding_dim": 128 ** 0.5,
        "encoder_layer_num": 6,
        "qkv_dim": 16,
        "head_num": 8,
        "logit_clipping": 10,
        "ff_hidden_dim": 512,
        "eval_type": "argmax",
    }
    optimizer_params = {
        "optimizer": {"lr": args.lr, "weight_decay": args.weight_decay},
        "scheduler": {"milestones": [3001], "gamma": 0.1},
    }
    trainer_params = {
        "use_cuda": use_cuda,
        "cuda_device_num": args.cuda_device,
        "epochs": args.epochs,
        "train_episodes": args.train_episodes,
        "train_batch_size": args.batch_size,
        "logging": {
            "model_save_interval": 10,
            "img_save_interval": 100,
            "log_image_params_1": {"json_foldername": "log_image_style", "filename": "style_tsp_100.json"},
            "log_image_params_2": {"json_foldername": "log_image_style", "filename": "style_loss_1.json"},
        },
        "model_load": {
            "enable": args.checkpoint is not None,
            "file": _resolve_path(args.checkpoint) if args.checkpoint else None,
        },
    }
    logger_params = {"log_file": {"desc": args.log_desc, "filename": "log.txt"}}

    create_logger(**logger_params)
    logger = logging.getLogger("root")
    logger.info("USE_CUDA: %s, CUDA_DEVICE_NUM: %s", use_cuda, args.cuda_device)

    trainer = Trainer(
        env_params=env_params,
        model_params=model_params,
        optimizer_params=optimizer_params,
        trainer_params=trainer_params,
    )
    copy_all_src(trainer.result_folder)
    trainer.run()


if __name__ == "__main__":
    main()
