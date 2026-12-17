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

from utils.utils import create_logger
from VRPTester import VRPTester as Tester


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VAS-LEHD on synthetic CVRP benchmarks.")
    parser.add_argument("--data_path", type=str, required=True, help="Path to CVRP test dataset (.txt).")
    parser.add_argument("--checkpoint", type=str, default=os.path.normpath(os.path.join(BASE_DIR, "../../checkpoints/lehd/vas_lehd_cvrp100.pt")), help="Path to trained VAS-LEHD CVRP checkpoint.")
    parser.add_argument("--test_episodes", type=int, default=128, help="Number of test instances.")
    parser.add_argument("--test_batch_size", type=int, default=128, help="Evaluation batch size.")
    parser.add_argument("--rrc_budget", type=int, default=0,
                        help="RRC iterations (0 = Greedy; paper evaluates 0, 50, 100, 300, 500, 1000).")
    parser.add_argument("--rrc_range", type=int, default=200, help="Maximum sub-tour length for RRC.")
    parser.add_argument("--random_delta_prob", type=int, default=0, help="Random delta probability parameter.")
    parser.add_argument("--image_resolution", type=int, default=224, help="Field image resolution P.")
    parser.add_argument("--vision_backbone", type=str, default="microsoft/swin-tiny-patch4-window7-224",
                        help="HuggingFace model name or local path for frozen Swin-T backbone.")
    parser.add_argument("--cuda_device_num", type=int, default=0, help="CUDA device index.")
    parser.add_argument("--no_cuda", action="store_true", help="Disable CUDA and run on CPU.")
    parser.add_argument("--run_name", type=str, default="test_vas_lehd_cvrp", help="Log directory suffix.")
    return parser.parse_args()


def main():
    args = parse_args()

    env_params = {
        "mode": "test",
        "data_path": _resolve_path(args.data_path),
        "sub_path": False,
        "RRC_budget": args.rrc_budget,
        "max_RRC_range": args.rrc_range,
        "random_delta_prob": args.random_delta_prob,
    }
    model_params = {
        "mode": "test",
        "embedding_dim": 128,
        "sqrt_embedding_dim": 128 ** 0.5,
        "decoder_layer_num": 6,
        "qkv_dim": 16,
        "head_num": 8,
        "ff_hidden_dim": 512,
        "image_resolution": args.image_resolution,
        "vision_backbone": args.vision_backbone,
    }
    tester_params = {
        "use_cuda": not args.no_cuda,
        "cuda_device_num": args.cuda_device_num,
        "test_episodes": args.test_episodes,
        "test_batch_size": args.test_batch_size,
        "model_load": {
            "checkpoint_path": _resolve_path(args.checkpoint),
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
    logger.info("Evaluating checkpoint: %s on %s (RRC_budget=%d)", _resolve_path(args.checkpoint), _resolve_path(args.data_path), args.rrc_budget)

    tester = Tester(env_params=env_params, model_params=model_params, tester_params=tester_params)
    score_optimal, score_student, gap = tester.run()
    logger.info("Final -> Optimal: %.4f | VAS-LEHD: %.4f | Gap: %.4f%%", score_optimal, score_student, gap)


if __name__ == "__main__":
    main()
