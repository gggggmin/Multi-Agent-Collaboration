#!/usr/bin/env python3
"""基于多智能体协同的需求驱动自动化测试生成与自愈方法研究 — 主入口"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from framework.rag import DocumentParser, SemanticChunker, Retriever
from framework.multi_agent import Coordinator, CaseCreator, AgentPipeline
from framework.code_gen import PageAgent, TestAgent
from framework.self_healing import SandboxExecutor, ErrorDiagnoser, HealingAgent
from experiments.evaluation import Evaluator
from config import REQUIREMENTS_DIR, GROUND_TRUTH_FILE, MAX_ITERATIONS


def cmd_rag(args):
    """RAG 模块：解析需求、构建索引"""
    print("=" * 50)
    print("  RAG 知识检索模块")
    print("=" * 50)

    parser = DocumentParser()
    chunker = SemanticChunker(parser)
    chunks = chunker.create_chunks(str(REQUIREMENTS_DIR))

    print(f"\n解析到 {len(chunks)} 个语义切片:")
    stats = chunker.chunk_stats(chunks)
    for module, count in stats["by_module"].items():
        print(f"  {module}: {count} 个切片")
    print(f"  类型分布: {stats['by_type']}")
    print(f"  平均切片长度: {stats['avg_chunk_length']} 字符")

    retriever = Retriever()
    retriever.build_index(chunks)

    if args.query:
        print(f"\n检索测试: query='{args.query}'")
        results = retriever.retrieve(args.query)
        for r in results:
            print(f"  [{r['metadata']['module']}] {r['metadata']['func_name']} (dist={r['distance']:.4f})")
            print(f"    {r['content'][:100]}...")

    return chunks


def cmd_generate(args):
    """多智能体博弈生成测试用例"""
    print("=" * 50)
    print("  多智能体博弈用例生成")
    print("=" * 50)

    # 先构建 RAG
    parser = DocumentParser()
    chunks = SemanticChunker(parser).create_chunks(str(REQUIREMENTS_DIR))
    retriever = Retriever()
    retriever.build_index(chunks)

    module = args.module or "login"
    req_chunks = retriever.retrieve_by_module(module)

    # 使用 RL-AGS 决策或固定轮次
    use_rl = not args.no_rl  # 默认使用 RL
    mode_name = "RL-AGS 自适应决策" if use_rl else "固定轮次"

    if args.no_auditor:
        print(f"[模式] 无 Auditor（直接生成）")
        creator = CaseCreator()
        cases = creator.generate(req_chunks, module)
        for c in cases:
            print(f"  [{c.get('type','?')}] {c.get('test_id','')}: {c.get('title','')}")
    else:
        print(f"[模式] Creator-Auditor 博弈 ({mode_name})")
        coordinator = Coordinator(use_rl=use_rl)
        result = coordinator.run(req_chunks, module)
        coordinator.print_summary(result)


def cmd_codegen(args):
    """生成测试脚本"""
    print("=" * 50)
    print("  测试脚本生成")
    print("=" * 50)

    page_agent = PageAgent()
    test_agent = TestAgent()

    sample_cases = [
        {"test_id": "TC-LOGIN-001", "module": "login", "title": "正确用户名密码登录",
         "steps": ["访问登录页", "输入用户名 testuser", "输入密码 password123", "点击登录"],
         "expected": "登录成功", "type": "正向"},
    ]

    pages = page_agent.generate(sample_cases, args.output)
    tests = test_agent.generate(sample_cases, pages, args.output)
    print(f"\n生成完成: {len(pages)} 个 Page Object, {len(tests)} 个测试文件")


def cmd_heal(args):
    """自愈测试"""
    print("=" * 50)
    print("  执行自愈模块（含 RL-HSS 策略选择）")
    print("=" * 50)

    executor = SandboxExecutor(args.dir)
    diagnoser = ErrorDiagnoser()
    healer = HealingAgent()

    exec_result = executor.run_script(args.script)
    print(f"执行结果: {'成功' if exec_result.get('success') else '失败'}")

    if not exec_result.get("success"):
        diagnosis = diagnoser.diagnose(exec_result)
        print(f"错误类型: {diagnosis['category']}")
        print(f"Traceback: {diagnosis['traceback'][:200]}")

        if args.fix:
            script_content = Path(args.script).read_text(encoding="utf-8")
            heal_result = healer.heal(script_content, diagnosis)
            if heal_result.get("fixed_code"):
                fix_path = args.script.replace(".py", "_fixed.py")
                Path(fix_path).write_text(heal_result["fixed_code"], encoding="utf-8")
                verify_result = executor.run_script(fix_path)
                heal_result["success"] = verify_result.get("success", False)
                healer.record_strategy_result(
                    heal_result.get("strategy", "unknown"),
                    heal_result.get("error_category", "unknown"),
                    heal_result["success"],
                )
                print(f"修复完成，策略: {heal_result.get('strategy', 'unknown')}")
                print(f"保存至: {fix_path}")
                print(f"二次验证: {'通过' if verify_result.get('success') else '失败'}")
            else:
                print("修复失败，所有策略均无效")


def cmd_pipeline(args):
    """运行完整智能体流水线"""
    print("=" * 50)
    print("  智能体实验流水线")
    print("=" * 50)

    generation_controller = None
    research = args.profile == "research"
    target = args.target or ("spree" if research else "flask")
    execute_tests = research if args.execute is None else args.execute
    heal_failures = research if args.heal is None else args.heal
    if args.heal and args.execute is False:
        raise SystemExit("--heal requires browser execution. Enable --execute or use the research profile.")
    model_path = args.safe_ppo_model
    if research and not (args.audit_threshold or args.no_rl or model_path):
        from config import ROOT_DIR

        model_path = ROOT_DIR / "artifacts/experiments/ppo_20261120/generation_ppo_seed_0.zip"
        if not model_path.is_file():
            raise SystemExit("Research checkpoint is missing. Set --safe-ppo-model or --audit-threshold.")
    if model_path or args.audit_threshold:
        from framework.rl.generation_controller import GenerationController

        generation_controller = GenerationController(model_path, first_safe_stop=research)
    healing_selector = None
    healing_policy = args.healing_policy or ("linucb" if research else "legacy")
    if healing_policy == "linucb":
        from config import LLM_API_KEY
        from framework.rl.contextual_healing_bandit import HealingStrategySelector
        from os import getenv

        healing_selector = HealingStrategySelector(
            allow_llm=not research and bool(LLM_API_KEY) and getenv("LLM_MOCK") != "1"
        )
    pipeline = AgentPipeline(
        modules=args.module or None,
        use_rl=not (args.no_rl or args.audit_threshold),
        output_dir=args.output or ("artifacts/generated/output_spree" if target == "spree" else "artifacts/generated/output"),
        execute_tests=execute_tests,
        heal_failures=execute_tests and heal_failures,
        generation_controller=generation_controller,
        healing_selector=healing_selector,
        regression_scripts=args.regression or (),
        test_timeout=args.test_timeout if args.test_timeout is not None else (180 if research else 30),
        target=target,
    )
    result = pipeline.run()

    metrics = result.get("metrics", {})
    coverage = metrics.get("coverage", {})
    hallucination = metrics.get("hallucination", {})
    healing = metrics.get("healing", {})

    print("\n流水线完成")
    print(f"  用例数: {result.get('num_cases', 0)}")
    print(f"  覆盖率: {coverage.get('coverage_pct', 'N/A')}%")
    code_generation = result["artifacts"]["code_generation"]
    if code_generation is not None:
        print(f"  浏览器用例绑定: {len(code_generation['mapped'])}/{result['num_cases']}")
    print(f"  幻觉率: {hallucination.get('hallucination_pct', 'N/A')}%")
    if result["healing_status"]["strategy_attempts"]:
        print(f"  自愈成功率: {healing.get('success_rate_pct', 'N/A')}%")
    else:
        print("  自愈成功率: 无有效分母（未尝试修复）")
    print(f"  结果文件: {result.get('result_path')}")

def cmd_train_rl(args):
    """训练 RL-AGS 模型"""
    print("=" * 50)
    print("  RL-AGS: 训练自适应博弈终止策略")
    print("=" * 50)

    from framework.rl import AGSTrainer

    trainer = AGSTrainer()
    result = trainer.train(total_timesteps=args.timesteps)
    trainer.save()
    print(f"\n训练完成！模型已保存至: {result['model_save_dir']}")


def cmd_experiment(args):
    """运行实验"""
    print("=" * 50)
    print("  实验运行")
    print("=" * 50)

    if args.type in ("full", "all"):
        from experiments.run_experiments import experiment_full
        experiment_full()

    if args.type in ("ablation", "all"):
        from experiments.run_experiments import experiment_ablation
        experiment_ablation()

    if args.type in ("rl", "all"):
        from experiments.run_experiments import experiment_rl_comparison
        experiment_rl_comparison()

    if args.type in ("healing", "all"):
        from experiments.run_experiments import experiment_healing_demo
        experiment_healing_demo()


def main():
    parser = argparse.ArgumentParser(
        description="基于多智能体协同的需求驱动自动化测试生成与自愈方法研究")
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # RAG
    p_rag = subparsers.add_parser("rag", help="RAG 知识检索")
    p_rag.add_argument("--query", "-q", default="", help="检索查询")

    # 生成（支持 RL）
    p_gen = subparsers.add_parser("generate", help="多智能体博弈生成用例")
    p_gen.add_argument("--module", "-m", default="login", help="模块名")
    p_gen.add_argument("--no-auditor", action="store_true", help="无 Auditor")
    p_gen.add_argument("--no-rl", action="store_true", help="禁用 RL-AGS，使用固定轮次")

    # 代码生成
    p_code = subparsers.add_parser("codegen", help="生成测试脚本")
    p_code.add_argument(
        "--output",
        "-o",
        default="artifacts/generated/output",
        help="输出目录",
    )

    # 自愈
    p_heal = subparsers.add_parser("heal", help="执行自愈")
    p_heal.add_argument("script", help="测试脚本路径")
    p_heal.add_argument("--dir", default=".", help="工作目录")
    p_heal.add_argument("--fix", action="store_true", help="启用自动修复")

    # 智能体流水线
    p_pipeline = subparsers.add_parser("pipeline", help="运行完整智能体流水线")
    p_pipeline.add_argument("--profile", choices=("legacy", "research"), default="research",
                            help="默认 research，启用修订 PPO、浏览器执行和 LinUCB 本地自愈")
    p_pipeline.add_argument("--target", choices=("spree", "flask"), help="研究模式默认 Spree，兼容模式默认 Flask")
    p_pipeline.add_argument("--module", "-m", action="append", help="模块名，可重复传入")
    p_pipeline.add_argument(
        "--output",
        "-o",
        help="输出目录，默认为所选系统的生成目录",
    )
    generation_group = p_pipeline.add_mutually_exclusive_group()
    generation_group.add_argument("--no-rl", action="store_true", help="禁用 RL-AGS")
    generation_group.add_argument("--safe-ppo-model", help="SafeGenerationEnv 训练的 PPO 模型路径")
    generation_group.add_argument("--audit-threshold", action="store_true", help="使用与 PPO 同样的质量约束和阈值规则")
    p_pipeline.add_argument("--execute", action=argparse.BooleanOptionalAction, help="执行生成的测试脚本")
    p_pipeline.add_argument("--heal", action=argparse.BooleanOptionalAction, help="对失败脚本启用自愈")
    p_pipeline.add_argument("--healing-policy", choices=("legacy", "linucb"))
    p_pipeline.add_argument("--regression", action="append", help="候选修复复测之外的独立 pytest 脚本或节点")
    p_pipeline.add_argument("--test-timeout", type=int, help="单个 pytest 子进程的超时秒数")

    # RL 训练
    p_rl = subparsers.add_parser("train-rl", help="训练 RL-AGS 模型")
    p_rl.add_argument("--timesteps", type=int, default=10000,
                      help="PPO 训练总步数")

    # 实验
    p_exp = subparsers.add_parser("experiment", help="运行实验")
    p_exp.add_argument("--type",
                       choices=["full", "ablation", "rl", "healing", "all"],
                       default="all",
                       help="实验类型 (full=完整, ablation=消融, rl=RL对比, healing=自愈, all=全部)")

    args = parser.parse_args()

    cmds = {
        "rag": cmd_rag,
        "generate": cmd_generate,
        "codegen": cmd_codegen,
        "heal": cmd_heal,
        "pipeline": cmd_pipeline,
        "train-rl": cmd_train_rl,
        "experiment": cmd_experiment,
    }

    cmd = cmds.get(args.command)
    if cmd:
        cmd(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
