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
DEFAULT_CKPT = os.path.normpath(os.path.join(BASE_DIR, "../../../checkpoints/pomo/vas_pomo_cvrp100.pt"))
os.chdir(BASE_DIR)
sys.path.insert(0, "..")
sys.path.insert(0, "../..")

from utils.utils import create_logger
from CVRPTester import CVRPTester as Tester


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VAS-POMO on CVRP instances")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--data_path", type=str, default=None, help="Optional saved .pt CVRP dataset; random if omitted")
    parser.add_argument("--problem_size", type=int, default=100)
    parser.add_argument("--pomo_size", type=int, default=100)
    parser.add_argument("--test_episodes", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--aug_factor", type=int, default=8)
    parser.add_argument("--no_aug", action="store_true")
    parser.add_argument("--cuda_device", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--log_desc", type=str, default="test_vas_pomo_cvrp")
    return parser.parse_args()


def main():
    args = parse_args()
    use_cuda = not args.cpu

    env_params = {"problem_size": args.problem_size, "pomo_size": args.pomo_size}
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
    tester_params = {
        "use_cuda": use_cuda,
        "cuda_device_num": args.cuda_device,
        "model_load": {"file": _resolve_path(args.checkpoint)},
        "test_episodes": args.test_episodes,
        "test_batch_size": args.batch_size,
        "augmentation_enable": not args.no_aug,
        "aug_factor": args.aug_factor,
        "aug_batch_size": args.batch_size,
        "test_data_load": {
            "enable": args.data_path is not None,
            "filename": _resolve_path(args.data_path) if args.data_path else None,
        },
    }
    logger_params = {"log_file": {"desc": args.log_desc, "filename": "log.txt"}}

    create_logger(**logger_params)
    logger = logging.getLogger("root")
    logger.info("USE_CUDA: %s, CUDA_DEVICE_NUM: %s", use_cuda, args.cuda_device)

    tester = Tester(env_params=env_params, model_params=model_params, tester_params=tester_params)
    tester.run()


if __name__ == "__main__":
    main()
