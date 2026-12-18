"""End-to-end agent pipeline for thesis experiments.

The pipeline wires the research agents into a reproducible experimental
workflow:
RAG -> Creator/Auditor -> Page Agent -> Test Agent -> optional execution.
"""
import json
from tempfile import NamedTemporaryFile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from config import (
    EXPERIMENT_MODULES,
    GROUND_TRUTH_FILE,
    REQUIREMENTS_DIR,
    RESULTS_DIR,
    SPREE_BROWSER_MODULES,
    SPREE_GROUND_TRUTH_FILE,
    SPREE_REQUIREMENTS_DIR,
)
from experiments.evaluation import Evaluator
from framework.code_gen import PageAgent, TestAgent
from framework.rag import DocumentParser, Retriever, SemanticChunker
from framework.self_healing import (
    ErrorDiagnoser,
    HealingAgent,
    SandboxExecutor,
    assess_repair,
)

from .coordinator import Coordinator


class AgentPipeline:
    """Coordinate all thesis agents in one reproducible run."""

    def __init__(
        self,
        modules: Optional[List[str]] = None,
        use_rl: bool = True,
        output_dir: str = "output",
        execute_tests: bool = False,
        heal_failures: bool = False,
        generation_controller=None,
        healing_selector=None,
        regression_scripts=(),
        test_timeout: int = 30,
        target: str = "flask",
    ):
        self.target = target
        self.modules = modules or list(SPREE_BROWSER_MODULES if target == "spree" else EXPERIMENT_MODULES)
        self.requirements_dir = SPREE_REQUIREMENTS_DIR if target == "spree" else REQUIREMENTS_DIR
        self.ground_truth = SPREE_GROUND_TRUTH_FILE if target == "spree" else GROUND_TRUTH_FILE
        self.use_rl = use_rl
        self.output_dir = Path(output_dir)
        self.execute_tests = execute_tests
        self.heal_failures = heal_failures
        self.generation_controller = generation_controller
        self.healing_selector = healing_selector
        self.regression_scripts = tuple(regression_scripts)
        self.test_timeout = test_timeout
        self.codegen_status = None

    def run(self) -> Dict:
        """Run the full agent workflow and persist a JSON experiment trace."""
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"[Pipeline] run_id={run_id}")
        print(f"[Pipeline] target={self.target}")
        print(f"[Pipeline] modules={', '.join(self.modules)}")

        chunks, retriever = self._build_rag()
        generation = self._run_generation(retriever)
        cases = [
            case
            for module_result in generation.values()
            if module_result.get("eligible_for_codegen", False)
            for case in module_result.get("cases", [])
        ]

        if cases:
            page_files, test_files = self._run_code_generation(cases)
        else:
            page_files, test_files = [], []
            print("[Pipeline] no audited cases eligible for code generation")
        execution_results = self._run_execution(test_files) if self.execute_tests else []
        healing_results = (
            self._run_healing(execution_results) if self.heal_failures else []
        )
        metrics = self._evaluate(cases, chunks, healing_results)
        failing_scripts = sum(not r.get("success", False) for r in execution_results)

        result = {
            "run_id": run_id,
            "target": self.target,
            "requirements_dir": str(self.requirements_dir),
            "modules": self.modules,
            "use_rl": self.use_rl,
            "generation_policy": (
                self.generation_controller.policy_name if self.generation_controller is not None
                else "legacy_ags" if self.use_rl else "legacy_audit"
            ),
            "healing_policy": "linucb" if self.healing_selector is not None else "legacy",
            "num_cases": len(cases),
            "generation": generation,
            "artifacts": {
                "output_dir": str(self.output_dir),
                "page_files": page_files,
                "test_files": test_files,
                "code_generation": self.codegen_status,
            },
            "execution": execution_results,
            "healing": healing_results,
            "execution_status": {
                "requested": self.execute_tests,
                "files_run": len(execution_results),
                "failed_files": failing_scripts,
            },
            "healing_status": {
                "requested": self.heal_failures,
                "failed_files_available": failing_scripts,
                "files_attempted": sum(bool(row.get("attempts")) for row in healing_results),
                "strategy_attempts": sum(row.get("attempts", 0) for row in healing_results),
                "regression_configured": bool(self.regression_scripts),
            },
            "metrics": metrics,
        }
        result_path = self._save_result(run_id, result)
        result["result_path"] = str(result_path)
        print(f"[Pipeline] result={result_path}")
        return result

    def _build_rag(self):
        print("[Pipeline] 1/5 build RAG index")
        parser = DocumentParser()
        chunker = SemanticChunker(parser)
        chunks = chunker.create_chunks(str(self.requirements_dir))
        retriever = Retriever(ephemeral=self.target == "spree" or self.generation_controller is not None)
        retriever.build_index(chunks)
        print(f"[Pipeline] chunks={len(chunks)}")
        return chunks, retriever

    def _run_generation(self, retriever: Retriever) -> Dict[str, Dict]:
        print("[Pipeline] 2/5 run Creator/Auditor agents")
        results: Dict[str, Dict] = {}
        for module in self.modules:
            req_chunks = retriever.retrieve_by_module(module)
            if not req_chunks:
                results[module] = {
                    "skipped": True,
                    "reason": "no requirement chunks found",
                    "cases": [],
                }
                print(f"[Pipeline] {module}: skipped, no chunks")
                continue

            coordinator = Coordinator(
                use_rl=self.use_rl, generation_controller=self.generation_controller,
                ground_truth_path=self.ground_truth if self.target == "spree" else None,
            )
            result = coordinator.run(req_chunks, module)
            results[module] = {
                "skipped": False,
                "total_iterations": result.get("total_iterations", 0),
                "passed": result.get("passed", False),
                "accepted": result.get("accepted", False),
                "eligible_for_codegen": result.get("eligible_for_codegen", False),
                "termination_status": result.get(
                    "termination_status", "unknown"
                ),
                "audit_summary": result.get("audit_summary", ""),
                "cases": result.get("cases", []),
                "history": result.get("history", []),
                "llm_calls": {"creator": len(coordinator.creator.usage), "auditor": len(coordinator.auditor.usage)},
            }
            print(
                f"[Pipeline] {module}: cases={len(results[module]['cases'])}, "
                f"iterations={results[module]['total_iterations']}"
            )
        return results

    def _run_code_generation(self, cases: List[Dict]):
        print("[Pipeline] 3/5 run Page/Test agents")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.target == "spree":
            from framework.code_gen.spree_workflows import SpreeTestAgent

            test_agent = SpreeTestAgent()
            test_files = test_agent.generate(cases, [], str(self.output_dir))
            self.codegen_status = test_agent.status
            return [], test_files
        page_agent = PageAgent()
        test_agent = TestAgent()
        page_files = page_agent.generate(cases, str(self.output_dir))
        test_files = test_agent.generate(cases, page_files, str(self.output_dir))
        return page_files, test_files

    def _run_execution(self, test_files: List[str]) -> List[Dict]:
        print("[Pipeline] 4/5 execute generated tests")
        executor = SandboxExecutor(str(self.output_dir))
        results = []
        for test_file in test_files:
            result = executor.run_script(test_file, timeout=self.test_timeout)
            result["script"] = test_file
            results.append(result)
        return results

    def _run_healing(self, execution_results: List[Dict]) -> List[Dict]:
        print("[Pipeline] 5/5 heal failed tests")
        diagnoser = ErrorDiagnoser()
        healer = HealingAgent()
        executor = SandboxExecutor(str(self.output_dir))
        healed = []
        for result in execution_results:
            if result.get("success"):
                continue
            script_path = Path(result["script"])
            diagnosis = diagnoser.diagnose(result)
            script_content = script_path.read_text(encoding="utf-8")
            if self.healing_selector is not None:
                candidate_path = script_path.with_name(f"{script_path.stem}_healed.py")

                def verify(candidate):
                    with NamedTemporaryFile(
                        mode="w", encoding="utf-8", dir=script_path.parent,
                        prefix="test_repair_", suffix=".py", delete=False,
                    ) as candidate_file:
                        candidate_file.write(candidate)
                    trial_path = Path(candidate_file.name)
                    try:
                        target = executor.run_script(str(trial_path), timeout=self.test_timeout)
                        target["target_passed"] = bool(target["success"])
                        regression = [
                            executor.run_script(str(script), timeout=self.test_timeout)
                            for script in self.regression_scripts
                        ] if self.regression_scripts and target["target_passed"] else []
                        target["regression_passed"] = (
                            all(r["success"] for r in regression) if regression else None
                        )
                        target["independent_regression"] = regression
                        assessment = assess_repair(
                            script_content,
                            candidate,
                            target_passed=target["target_passed"],
                            regression_passed=target["regression_passed"],
                        )
                        target["trust"] = assessment.trust
                        target["spurious"] = assessment.spurious
                        target["trust_assessment"] = assessment.to_dict()
                        if assessment.spurious:
                            target["success"] = False
                        elif self.regression_scripts:
                            target["success"] = (
                                target["target_passed"] and target["regression_passed"] is True
                            )
                        return target
                    finally:
                        trial_path.unlink(missing_ok=True)

                heal_result = healer.heal_contextually(
                    script_content, diagnosis, self.healing_selector, verify
                )
                if heal_result["success"]:
                    candidate_path.write_text(heal_result["fixed_code"], encoding="utf-8")
                    heal_result["fixed_script"] = str(candidate_path)
                    heal_result["verification"] = heal_result["history"][-1]["verification"]
                heal_result.update(script=str(script_path), diagnosis=diagnosis)
                healed.append(heal_result)
                continue

            heal_result = healer.heal(script_content, diagnosis)
            if heal_result.get("fixed_code"):
                fixed_path = script_path.with_name(f"{script_path.stem}_healed.py")
                fixed_path.write_text(heal_result["fixed_code"], encoding="utf-8")
                verification = executor.run_script(str(fixed_path), timeout=self.test_timeout)
                heal_result["fixed_script"] = str(fixed_path)
                heal_result["verification"] = verification
                heal_result["success"] = verification.get("success", False)
                healer.record_strategy_result(
                    heal_result.get("strategy", "unknown"),
                    heal_result.get("error_category", "unknown"),
                    heal_result["success"],
                )
            heal_result["script"] = str(script_path)
            heal_result["diagnosis"] = diagnosis
            healed.append(heal_result)
        return healed

    def _evaluate(
        self,
        cases: List[Dict],
        chunks: List[Dict],
        healing_results: List[Dict],
    ) -> Dict:
        evaluator = Evaluator(str(self.ground_truth), modules=self.modules)
        chunk_dicts = [c.to_dict() if hasattr(c, "to_dict") else c for c in chunks]
        return {
            "coverage": evaluator.requirement_coverage(cases),
            "coverage_scope": "selected_modules_reference_match",
            "hallucination": evaluator.hallucination_rate(cases, chunk_dicts),
            "healing": evaluator.healing_success_rate(healing_results),
        }

    def _save_result(self, run_id: str, result: Dict) -> Path:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = RESULTS_DIR / f"agent_pipeline_{run_id}.json"
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path
