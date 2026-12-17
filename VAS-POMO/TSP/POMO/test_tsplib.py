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
DEFAULT_CKPT = os.path.normpath(os.path.join(BASE_DIR, "../../../checkpoints/pomo/vas_pomo_tsp100.pt"))
os.chdir(BASE_DIR)
sys.path.insert(0, "..")
sys.path.insert(0, "../..")

from utils.utils import create_logger
from TSPTester import TSPTester as Tester


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VAS-POMO on TSPLIB instances")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--data_path", type=str, required=True, help="Path to TSPLIB dataset file (e.g., TSPlib_70instances.txt)")
    parser.add_argument("--test_episodes", type=int, default=70)
    parser.add_argument("--begin_index", type=int, default=0)
    parser.add_argument("--aug_factor", type=int, default=8)
    parser.add_argument("--no_aug", action="store_true")
    parser.add_argument("--cuda_device", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--log_desc", type=str, default="test_vas_pomo_tsplib")
    return parser.parse_args()


def main():
    args = parse_args()
    use_cuda = not args.cpu

    env_params = {
        "problem_size": 100,
        "pomo_size": 100,
        "data_path": _resolve_path(args.data_path),
        "is_tsplib": True,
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
    tester_params = {
        "use_cuda": use_cuda,
        "cuda_device_num": args.cuda_device,
        "model_load": {"file": _resolve_path(args.checkpoint)},
        "test_episodes": args.test_episodes,
        "begin_index": args.begin_index,
        "test_batch_size": 1,
        "augmentation_enable": not args.no_aug,
        "aug_factor": args.aug_factor,
        "aug_batch_size": 1,
    }
    logger_params = {"log_file": {"desc": args.log_desc, "filename": "log.txt"}}

    create_logger(**logger_params)
    logger = logging.getLogger("root")
    logger.info("USE_CUDA: %s, CUDA_DEVICE_NUM: %s", use_cuda, args.cuda_device)

    tester = Tester(env_params=env_params, model_params=model_params, tester_params=tester_params)
    tester.run()


if __name__ == "__main__":
    main()
