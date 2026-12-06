"""Standalone manual interactive CLI for text-only ALFWorld."""

import argparse
import os
import random
import sys
from typing import Any, Dict, List, Optional


SPLIT_DIR_MAP = {
    "eval_out_of_distribution": "valid_unseen",
    "eval_in_distribution": "valid_seen",
    "train": "train",
}


def build_config(data_dir: str, seed: int, max_steps: int) -> Dict[str, Any]:
    """Build an in-memory ALFWorld config dictionary matching base_config.yaml."""
    return {
        "dataset": {
            "data_path": os.path.join(data_dir, "json_2.1.1", "train"),
            "eval_id_data_path": os.path.join(data_dir, "json_2.1.1", "valid_seen"),
            "eval_ood_data_path": os.path.join(data_dir, "json_2.1.1", "valid_unseen"),
            "num_train_games": -1,
            "num_eval_games": -1,
        },
        "logic": {
            "domain": os.path.join(data_dir, "logic", "alfred.pddl"),
            "grammar": os.path.join(data_dir, "logic", "alfred.twl2"),
        },
        "env": {
            "type": "AlfredTWEnv",
            "domain_randomization": False,
            "task_types": [1, 2, 3, 4, 5, 6],
            "expert_timeout_steps": 150,
            "expert_type": "handcoded",
            "goal_desc_human_anns_prob": 0.0,
        },
        "general": {
            "random_seed": seed,
            "use_cuda": False,
            "training_method": "dagger",
            "hide_init_receptacles": False,
        },
        "rl": {"training": {"max_nb_steps_per_episode": max_steps}},
        "dagger": {"training": {"max_nb_steps_per_episode": max_steps}},
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for manual ALFWorld play."""
    default_data_dir = os.environ.get(
        "ALFWORLD_DATA", os.path.expanduser("~/.cache/alfworld")
    )
    parser = argparse.ArgumentParser(
        description="Manually play one text-only ALFWorld episode."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed for deterministic task selection (default: 42).",
    )
    parser.add_argument(
        "--split",
        choices=list(SPLIT_DIR_MAP.keys()),
        default="eval_out_of_distribution",
        help="Dataset split to sample a task from (default: eval_out_of_distribution).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50,
        help="Maximum steps per episode (default: 50).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=default_data_dir,
        help="Path to ALFWorld data directory (default: $ALFWORLD_DATA or ~/.cache/alfworld).",
    )
    return parser.parse_args(argv)


def print_admissible_commands(info: Dict[str, Any]) -> None:
    """Display numbered admissible commands for the current state."""
    commands = info.get("admissible_commands", [[]])[0]
    if not commands:
        print("当前暂无可用的合法动作列表。")
        return
    print(f"\n当前共有 {len(commands)} 个合法动作：")
    for idx, cmd in enumerate(commands, start=1):
        print(f"  {idx:>2}. {cmd}")


def format_task_label(game_file: str) -> str:
    """Return a concise readable label from a game file path."""
    parent = os.path.basename(os.path.dirname(game_file))
    grandparent = os.path.basename(os.path.dirname(os.path.dirname(game_file)))
    return os.path.join(grandparent, parent, os.path.basename(game_file))


def main(argv: Optional[List[str]] = None) -> int:
    """Run one deterministic manual ALFWorld text episode."""
    args = parse_args(argv)
    data_dir = os.path.abspath(os.path.expanduser(args.data_dir))
    os.environ["ALFWORLD_DATA"] = data_dir

    try:
        from alfworld.agents.environment import get_environment
    except ImportError as exc:
        print(
            "导入 alfworld 失败。\n"
            "原生 Windows 编译 textworld/jericho 容易缺少 POSIX 构建工具，"
            "建议在 WSL 2 (Ubuntu) 或 Google Colab 中执行：\n"
            "  pip install alfworld\n"
            f"详细错误: {exc}",
            file=sys.stderr,
        )
        return 1

    split_path = os.path.join(data_dir, "json_2.1.1", SPLIT_DIR_MAP[args.split])
    if not os.path.isdir(split_path):
        print(
            f"未找到 ALFWorld 任务数据目录: {split_path}\n"
            "请先下载纯文本数据，或通过 --data-dir / ALFWORLD_DATA 指定数据目录：\n"
            "  alfworld-download",
            file=sys.stderr,
        )
        return 1

    random.seed(args.seed)
    try:
        import numpy as np

        np.random.seed(args.seed)
    except ImportError:
        pass

    config = build_config(data_dir=data_dir, seed=args.seed, max_steps=args.max_steps)
    tw_env = get_environment("AlfredTWEnv")(config, train_eval=args.split)
    if not tw_env.game_files:
        print(f"在 split={args.split} 中未找到可解任务文件。", file=sys.stderr)
        return 1

    # Sort before sampling so filesystem traversal order does not break seed determinism.
    tw_env.game_files.sort()
    selected_game = random.Random(args.seed).choice(tw_env.game_files)
    tw_env.game_files = [selected_game]
    tw_env.num_games = 1

    env = tw_env.init_env(batch_size=1)
    step = 0
    won = False
    done = False

    try:
        obs, info = env.reset()
        print("=" * 60)
        print(f"Split : {args.split} | Seed : {args.seed} | Max Steps : {args.max_steps}")
        print(f"Task  : {format_task_label(selected_game)}")
        print("提示  : 输入动作命令交互；输入 help 查看当前合法动作；输入 quit 退出。")
        print("=" * 60)
        print(f"[Step 0] Observation:\n{obs[0]}")

        while not done:
            try:
                cmd = input(
                    f"\n[Step {step + 1}/{args.max_steps}] 请输入动作 (help 查看合法动作 | quit 退出) > "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n检测到中断，退出游戏。")
                break

            if not cmd:
                continue
            if cmd.lower() == "quit":
                print("已手动退出游戏。")
                break
            if cmd.lower() == "help":
                print_admissible_commands(info)
                continue

            obs, scores, dones, info = env.step([cmd])
            step += 1
            score = float(scores[0])
            done = bool(dones[0])
            won = bool(info.get("won", [False])[0]) or (score > 0)

            print(f"\n[Step {step}] Observation:\n{obs[0]}")
            print(f"状态: Score={score} | Won={won} | Done={done}")
    finally:
        env.close()

    print("\n" + "=" * 60)
    print(f"游戏结束 | 是否成功: {'成功' if won else '未成功'} | 总步数: {step}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    exit_code = main()
    if exit_code != 0:
        sys.exit(exit_code)
