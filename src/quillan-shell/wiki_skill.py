"""WikiSkill [159] -- Phase 6: delegates to quillan_continual store.
Legacy success-only dict + hardcoded C:/ path removed. Root must be
declared (sandboxed workspace path); failures compiled, not discarded."""
from quillan_continual import WikiSkillStore, Measurement  # noqa: F401
__all__ = ["WikiSkill", "WikiSkillStore", "Measurement"]

class WikiSkill:
    def __init__(self, root):
        self.store = WikiSkillStore(root)
    def consolidate(self, experience):
        # experience: dict with success bool + summary; trace immutable,
        # pattern compiled (failure modes included), skill gated separately
        h = self.store.record_trace(experience)
        kind = "successful_strategy" if experience["success"] else "failure_mode"
        self.store.compile_pattern(str(experience["id"]), experience["summary"], kind=kind)
        return {"trace_hash": h, "kind": kind}
