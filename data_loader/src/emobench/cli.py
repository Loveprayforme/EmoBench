"""Command-line entry points for EmoBench loading and evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EmoBench 数据加载与模型评测")
    subparsers = parser.add_subparsers(dest="command", required=True)

    patient = subparsers.add_parser("load-patient", help="处理一位或全部患者的支持任务")
    patient.add_argument("--config", type=Path, required=True, help="YAML配置路径")
    target = patient.add_mutually_exclusive_group(required=True)
    target.add_argument("--patient", help="患者目录名或可唯一匹配的患者编号")
    target.add_argument(
        "--all",
        dest="all_patients",
        action="store_true",
        help="显式处理data_root下的全部患者",
    )

    prepare = subparsers.add_parser("prepare-speech", help="准备语音处理模型")
    prepare.add_argument("--config", type=Path, required=True, help="YAML配置路径")

    frames = subparsers.add_parser(
        "prepare-reaction-frames",
        help="为患者反应视频离线抽取候选帧并生成QC清单",
    )
    frames.add_argument("--config", type=Path, required=True, help="离线反应帧YAML配置")
    frame_target = frames.add_mutually_exclusive_group(required=True)
    frame_target.add_argument("--patient", help="患者目录名或可唯一匹配的患者编号")
    frame_target.add_argument(
        "--all",
        dest="all_patients",
        action="store_true",
        help="处理structured_input_root下的全部患者",
    )

    scales = subparsers.add_parser(
        "evaluate-scales",
        help="按一名患者×一种量表×一个任务的粒度执行七量表评测",
    )
    scales.add_argument("--config", type=Path, required=True, help="七量表评测YAML配置")
    scales.add_argument("--patient", required=True, help="患者目录名或可唯一匹配的患者编号")
    scales.add_argument("--scale", help="只评测指定量表ID；省略时评测全部7种")
    scales.add_argument("--task", help="只评测指定任务ID；省略时评测全部9种")
    scales.add_argument("--dry-run", action="store_true", help="构造并检查请求，不调用模型")
    scales.add_argument(
        "--no-resume",
        action="store_true",
        help="即使prediction.json已存在也重新评测；默认断点续跑并跳过已有结果",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "load-patient":
        from .config import load_config
        from .pipeline import PatientLoaderPipeline

        pipeline = PatientLoaderPipeline(
            load_config(args.config),
            progress=lambda message: print(message, flush=True),
        )
        written = (
            pipeline.load_patients()
            if args.all_patients
            else pipeline.load_patient(args.patient)
        )
        for path in written:
            print(path)
        print(f"generated_files={len(written)}")
        return 0
    if args.command == "prepare-speech":
        from .config import load_config
        from .pipeline import PatientLoaderPipeline

        config = load_config(args.config)
        pipeline = PatientLoaderPipeline(config, progress=lambda message: print(message, flush=True))
        cache = pipeline.speech_processor.prepare_transcription_model()
        print(f"speech_model={config.speech.transcription_model}")
        print(f"cache_directory={cache}")
        print("status=ready")
        return 0
    if args.command == "prepare-reaction-frames":
        from .reaction_frames import load_reaction_frame_config, prepare_reaction_frames

        config = load_reaction_frame_config(args.config)
        stats = prepare_reaction_frames(
            config,
            patient_identifier=args.patient,
            all_patients=args.all_patients,
            progress=lambda message: print(message, flush=True),
        )
        for key, value in stats.items():
            print(f"{key}={value}")
        print("status=reaction-frames-ready")
        return 0
    if args.command == "evaluate-scales":
        from .scale_evaluator import ScaleEvaluator, load_scale_config

        evaluator = ScaleEvaluator(load_scale_config(args.config))
        scales = [args.scale] if args.scale else None
        tasks = [args.task] if args.task else None
        print(f"reaction_input={evaluator.reaction_input_mode}")
        print(f"output_root={evaluator.effective_output_root}")
        if args.dry_run:
            prepared = evaluator.prepare_matrix(args.patient, scale_ids=scales, task_ids=tasks)
            combinations = [f"{item['scale_id']}__{item['task_id']}" for item in prepared]
            print(f"subject_id={prepared[0]['subject_id'] if prepared else ''}")
            print(f"scale_count={len(set(item['scale_id'] for item in prepared))}")
            print(f"task_count={len(set(item['task_id'] for item in prepared))}")
            print(f"request_count={len(prepared)}")
            print(f"image_included_count={sum(item['stats']['image_included_count'] for item in prepared)}")
            print(
                "reaction_frame_included_count="
                + str(sum(item['stats'].get('reaction_frame_included_count', 0) for item in prepared))
            )
            print(f"video_included_count={sum(item['stats']['video_included_count'] for item in prepared)}")
            print(f"max_input_characters={max((item['input_characters'] for item in prepared), default=0)}")
            print("combinations=" + ",".join(combinations))
            print("status=dry-run-ready")
            return 0
        result = evaluator.evaluate_matrix(
            args.patient,
            scale_ids=scales,
            task_ids=tasks,
            resume=not args.no_resume,
        )
        for path in result["written"]:
            print(path)
        print(f"written={len(result['written'])}")
        print(f"skipped={len(result['skipped'])}")
        print(f"failures={len(result['failures'])}")
        for failure in result["failures"]:
            print(
                f"failed_combination={failure['scale_id']}__{failure['task_id']} error={failure['error']}",
                flush=True,
            )
        return 1 if result["failures"] else 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
