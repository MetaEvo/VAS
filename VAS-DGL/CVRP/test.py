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
DEFAULT_CKPT = os.path.normpath(os.path.join(BASE_DIR, "../../checkpoints/dgl/vas_dgl_cvrp100.pt"))
os.chdir(BASE_DIR)
sys.path.insert(0, "..")
sys.path.insert(0, "../..")

from utils.utils import create_logger
from CVRPTester import CVRPTester as Tester


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VAS-DGL on CVRP")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--data_path", type=str, required=True, help="Path to CVRP dataset file or directory")
    parser.add_argument("--problem_size", type=int, default=1000)
    parser.add_argument("--test_episodes", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--aug_size", type=int, default=8)
    parser.add_argument("--beam_size", type=int, default=1)
    parser.add_argument("--knn", type=int, default=30)
    parser.add_argument("--depot_knn", type=int, default=20)
    parser.add_argument("--test_mode", type=str, default="aug_test", choices=["aug_test", "pomo_test"])
    parser.add_argument("--vas_mode", type=str, default="decoder", choices=["decoder", "none"])
    parser.add_argument("--cuda_device", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--log_desc", type=str, default="test_vas_dgl_cvrp")
    return parser.parse_args()


def main():
    args = parse_args()
    use_cuda = not args.cpu
    append_information = [True, True, True, False, True, True, False, False, False, False, False, False, False]

    env_params = {
        "data_path": _resolve_path(args.data_path),
        "mode": "test",
        "append_information": append_information,
        "pomo_size": args.aug_size if args.test_mode == "pomo_test" else 1,
        "aug_size": args.aug_size,
        "aggregation_nums": 10,
        "test_mode": args.test_mode,
    }
    model_params = {
        "mode": "test",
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
    }
    optimizer_params = {
        "optimizer": {"lr": 1e-4, "weight_decay": 1e-6},
        "scheduler": {"milestones": list(range(1, 150)), "gamma": 0.97},
    }
    tester_params = {
        "use_cuda": use_cuda,
        "cuda_device_num": args.cuda_device,
        "test_mode": args.test_mode,
        "test_episodes_all": args.test_episodes,
        "test_episodes": args.test_episodes,
        "test_batch_size": args.batch_size,
        "beam_size": args.beam_size,
        "problem_size": args.problem_size,
        "knn": args.knn,
        "depot_knn": args.depot_knn,
        "model_load": {
            "enable": True,
            "path": "",
            "file": _resolve_path(args.checkpoint),
        },
    }
    logger_params = {"log_file": {"desc": args.log_desc, "filename": "log.txt"}}

    create_logger(**logger_params)
    logger = logging.getLogger("root")
    logger.info("USE_CUDA: %s, CUDA_DEVICE_NUM: %s", use_cuda, args.cuda_device)

    valid_params = {
        "sgbs_beta": 10,
        "sgbs_gamma_minus1": 9,
        "aug_factor": args.aug_size,
        "valid_batch_size": 4,
    }
    tester = Tester(
        env_params=env_params,
        model_params=model_params,
        optimizer_params=optimizer_params,
        tester_params=tester_params,
        valid_params=valid_params,
    )
    tester.run()


if __name__ == "__main__":
    main()
