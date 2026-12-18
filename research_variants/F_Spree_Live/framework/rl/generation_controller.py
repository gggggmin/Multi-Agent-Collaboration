"""Apply the generation benchmark policy to observed Creator–Auditor rounds."""

import re
import unicodedata

from .safe_generation_env import ACTION_NAMES, GenerationAction, SafeGenerationEnv


def _normalize_reference(text):
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return re.sub(r"^功能\s*(\d+)\s*:\s*", r"功能\1:", normalized)


class GenerationController:
    def __init__(self, model_path=None, *, first_safe_stop=False, defects_first=False):
        if model_path is not None and defects_first:
            raise ValueError("The defect-priority baseline does not use a PPO model")
        self.env = SafeGenerationEnv()
        self.model = None
        self.first_safe_stop = first_safe_stop
        self.defects_first = defects_first
        if model_path is not None:
            from stable_baselines3 import PPO

            self.model = PPO.load(model_path, device="cpu")
            if (
                self.model.observation_space.shape != self.env.observation_space.shape
                or getattr(self.model.action_space, "n", None) != self.env.action_space.n
            ):
                raise ValueError("Expected a model trained in SafeGenerationEnv")

    @staticmethod
    def _references(cases, chunks):
        requirements = set()
        aliases = {}
        for chunk in chunks:
            name = chunk.get("metadata", chunk).get("func_name")
            if not name:
                continue
            canonical = _normalize_reference(name)
            requirements.add(canonical)
            aliases[canonical] = canonical
            heading = re.match(r"^\s*##\s+(功能\s*\d+\s*[:：]\s*.+)", chunk.get("content", ""))
            if heading:
                aliases[_normalize_reference(heading.group(1))] = canonical
        covered = set()
        supported_cases = 0
        for case in cases:
            references = case.get("requirement_refs") or [case.get("requirement", "")]
            if isinstance(references, str):
                references = [references]
            if not isinstance(references, list):
                continue
            cited = {_normalize_reference(ref) for ref in references if isinstance(ref, str)}
            covered.update(aliases[ref] for ref in cited if ref in aliases)
            if cited and cited <= aliases.keys():
                supported_cases += 1
        return (
            len(covered) / len(requirements) if requirements else 0.0,
            supported_cases / len(cases) if cases else 0.0,
        )

    def decide(self, cases, chunks, audit, iteration, previous_coverage):
        coverage, reference_rate = self._references(cases, chunks)
        issues = audit.get("issues", [])
        state = {
            "current_iteration": iteration,
            "num_errors": sum(i.get("severity") == "error" for i in issues),
            "num_warnings": sum(i.get("severity") == "warning" for i in issues),
            "num_hallucinations": sum(i.get("type") == "hallucination" for i in issues),
            "coverage": coverage,
            "coverage_delta": coverage - previous_coverage if iteration > 1 else 0.0,
            "evidence_consistency": reference_rate,
            "accumulated_cost": float(iteration - 1),
        }
        return self.decide_state(state, audit_passed=bool(audit.get("passed")))

    def decide_state(self, state, *, audit_passed):
        """Apply the policy to audited state features, including archived observations."""
        observation, _ = self.env.reset(options={"state": state})
        if self.model is None:
            if self.env.safe_to_accept:
                proposal = GenerationAction.ACCEPT
            elif self.defects_first and (self.env.num_errors or self.env.num_hallucinations):
                proposal = GenerationAction.REVISE_CONSISTENCY
            else:
                proposal = self.env.recommended_revision_action()
        else:
            action, _ = self.model.predict(observation, deterministic=True)
            proposal = int(action)
        gate_allows_accept = self.env.safe_to_accept and audit_passed
        action = self.env.project_safe_action(proposal)
        if self.first_safe_stop and gate_allows_accept:
            action = GenerationAction.ACCEPT
        # A failing audit can also carry a blocking condition outside its issue list.
        if action == GenerationAction.ACCEPT and not audit_passed:
            action = GenerationAction.REVISE_CONSISTENCY
        return {
            "state": state,
            "requested_action": ACTION_NAMES[proposal],
            "action": ACTION_NAMES[action],
            "gate_allows_accept": gate_allows_accept,
            "policy": self.policy_name,
        }

    @property
    def policy_name(self):
        if self.model is None:
            return "defects_first_rule" if self.defects_first else "audit_threshold_rule"
        return "revision_ppo" if self.first_safe_stop else "safe_ppo"
