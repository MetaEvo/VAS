import argparse
import logging
import os
import sys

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
from CVRPTrainer import CVRPTrainer as Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train VAS-DGL on CVRP")
    parser.add_argument("--problem_size", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--loops_per_epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--beam_size", type=int, default=4)
    parser.add_argument("--knn", type=int, default=30)
    parser.add_argument("--depot_knn", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--vas_mode", type=str, default="decoder", choices=["decoder", "none"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint to resume/warm-start")
    parser.add_argument("--cuda_device", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--log_desc", type=str, default="train_vas_dgl_cvrp")
    return parser.parse_args()


def main():
    args = parse_args()
    use_cuda = not args.cpu
    append_information = [True, True, True, False, True, True, False, False, False, False, False, False, False]

    env_params = {
        "mode": "train",
        "sub_path": False,
        "replace_size": 4,
        "append_information": append_information,
        "pomo_size": 16,
        "aggregation_nums": 10,
        "max_replace_ratio": 0.125,
        "min_replace_ratio": 0.125,
    }
    model_params = {
        "mode": "train",
        "embedding_dim": 128,
        "sqrt_embedding_dim": 128 ** 0.5,
        "decoder_layer_num": 3,
        "qkv_dim": 16,
        "head_num": 8,
        "ff_hidden_dim": 512,
        "append_information": append_information,
        "vas_mode": args.vas_mode,
        "vas_image_size": 224,
        "vas_micro_batch_size": 32,
        "vas_backbone": "microsoft/swin-tiny-patch4-window7-224",
        "vas_cvrp_scalar_local_transform": False,
        "vas_cvrp_scalar_min_upper": 1.0 - (50.0 + 10.0) / (250.0 + 10.0),
    }
    optimizer_params = {
        "optimizer": {"lr": args.lr, "weight_decay": args.weight_decay},
        "scheduler": {"milestones": list(range(1, 200)), "gamma": 0.97},
    }
    trainer_params = {
        "use_cuda": use_cuda,
        "cuda_device_num": args.cuda_device,
        "epochs": args.epochs,
        "train_episodes": 1000000,
        "train_batch_size": args.batch_size,
        "step_size": args.batch_size,
        "problem_size": args.problem_size,
        "knn": args.knn,
        "depot_knn": args.depot_knn,
        "loop_in_one_epoch": 1,
        "loops_per_epoch": args.loops_per_epoch,
        "torch_compile_mode": "none",
        "beam_size": args.beam_size,
        "keep_threshold": 2,
        "logging": {
            "model_save_interval": 1,
            "img_save_interval": 3000,
            "log_image_params_1": {"json_foldername": "log_image_style", "filename": "style_tsp_100.json"},
            "log_image_params_2": {"json_foldername": "log_image_style", "filename": "style_loss_1.json"},
            "log_image_params_3": {"json_foldername": "log_image_style", "filename": "style_tsp_100.json"},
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
    copy_all_src(trainer.result_folder, BASE_DIR)
    trainer.run()


if __name__ == "__main__":
    main()
