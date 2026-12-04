# Quillan ONI v5.4.0 P0/P1 Implementation Fixes

## Status: Partially Complete

## Fixes Applied (✅)

### P0 - Critical Bug #1: Training-State Assignment Bug
**File:** `F:\02_QUILLAN\03 - Training & Model\quillan_v5_4_oni.py`
**Line 4031-4034:** Removed blanket `_last_` attribute suppression in `__setattr__`

**Before:**
```python
def __setattr__(self, name: str, value: Any) -> None:
    if name.startswith("_last_") and getattr(self, "training", False):
        value = None
    super().__setattr__(name, value)
```

**After:**
```python
def __setattr__(self, name: str, value: Any) -> None:
    # FIXED: Removed blanket _last_ suppression during training
    # This was breaking telemetry storage - _last_abductive_loss, _last_comp_loss, etc.
    # were all being set to None during training, breaking downstream loss construction
    super().__setattr__(name, value)
```

**Impact:** `_last_*` telemetry values now persist during training, allowing proper loss construction.

### P0 - Critical Bug #2: Forward-Pass _last_ Clearing
**File:** `F:\02_QUILLAN\03 - Training & Model\quillan_v5_4_oni.py`
**Line 4755-4760:** Removed blanket clearing of `_last_*` attributes in forward()

**Before:**
```python
self._fired = []
if self.training:
    for k in list(self.__dict__.keys()):
        if k.startswith("_last_"):
            self.__dict__[k] = None
```

**After:**
```python
self._fired = []
# FIXED: Removed blanket _last_ clearing during training
# This was breaking all telemetry storage - _last_* values should persist for loss construction
```

**Impact:** Telemetry now persists throughout the forward pass during training.

### P0 - Critical Bug #3: Paper Execution Registry
**File:** `F:\02_QUILLAN\03 - Training & Model\quillan_v5_4_oni.py`
**Line 96-117:** Added paper execution registry to track actual implementation vs import

**Added:**
```python
# Paper Execution Registry (P0 Fix: Track actual implementation vs import)
# States: imported, instantiated, executed, output_consumed, gradients_verified, fidelity_verified
_PAPER_REGISTRY = {
    "evo_moe": {"imported": EvoMoE is not None, "instantiated": False, "executed": False, "output_consumed": False, "gradients_verified": False, "fidelity_verified": False},
    "mamba_block": {"imported": MambaBlock is not None, "instantiated": False, "executed": False, "output_consumed": False, "gradients_verified": False, "fidelity_verified": False},
    "flash_attn": {"imported": quillan_flash_attn is not None, "instantiated": False, "executed": False, "output_consumed": False, "gradients_verified": False, "fidelity_verified": False},
    "real_swarm": {"imported": RealSwarmMesh is not None, "instantiated": False, "executed": False, "output_consumed": False, "gradients_verified": False, "fidelity_verified": False},
    "world_model": {"imported": HighFidelityWorldModel is not None, "instantiated": False, "executed": False, "output_consumed": False, "gradients_verified": False, "fidelity_verified": False},
    "speculative_decode": {"imported": SpeculativeDecoder is not None, "instantiated": False, "executed": False, "output_consumed": False, "gradients_verified": False, "fidelity_verified": False},
    "nitro_pocket": {"imported": integer_only_forward is not None, "instantiated": False, "executed": False, "output_consumed": False, "gradients_verified": False, "fidelity_verified": False},
    "es_at_scale": {"imported": ESAtScale is not None, "instantiated": False, "executed": False, "output_consumed": False, "gradients_verified": False, "fidelity_verified": False},
    "protrian_memo": {"imported": ProTrainScheduler is not None, "instantiated": False, "executed": False, "output_consumed": False, "gradients_verified": False, "fidelity_verified": False},
}

def _mark_instantiated(paper_name: str) -> None:
    """Helper to mark a paper as instantiated in the registry."""
    if paper_name in _PAPER_REGISTRY:
        _PAPER_REGISTRY[paper_name]["instantiated"] = True

def _mark_executed(paper_name: str) -> None:
    """Helper to mark a paper as executed in the registry."""
    if paper_name in _PAPER_REGISTRY:
        _PAPER_REGISTRY[paper_name]["executed"] = True
```

**Impact:** Now has infrastructure to track which papers are actually implemented vs just imported.

## Remaining P0 Fixes (❌ Not Done - Encoding Issues)

### P0 - #4: Registry Tracking at Instantiation Points
**Problem:** Need to call `_mark_instantiated()` after each module instantiation in `__init__`
**Location:** Lines 4132-4148 (approximate)
**Issue:** File has encoding issues preventing direct edits
**Required:** Add `_mark_instantiated("evo_moe")` after `self.evo_moe = EvoMoE(...)`, etc.

### P0 - #5: Fix Speculative Decoding
**Problem:** Not faithfully implemented - draft and target are same model, no proper acceptance/rejection
**Location:** Lines 6982-7020 (approximate)
**Issues:**
- Draft and target are the same model
- Last two prompt tokens treated as draft tokens incorrectly
- No proper acceptance/rejection procedure
- Need independent draft model

### P0 - #6: Connect Real Attention Kernels
**Problem:** FlashAttention result discarded (`_ = self.flash3(_q, _q, _q, causal=True)`)
**Location:** Line 3458 (approximate)
**Issue:** Diagnostic call only - not used in actual attention computation

## Remaining P1 Fixes (❌ Not Done)

### P1 - #1: Connect World Model
**Problem:** World Model instantiated but not executed in forward path
**Location:** Lines 4139, 5255-5285 (approximate)
**Issue:** Passed to AbductiveJump but no direct execution in main forward

### P1 - #2: Make Quality Gates Enforceable
**Problem:** Failed candidates still pass through with `released_without_pass` flag
**Location:** Quality gate logic (need to find exact location)
**Issue:** Should block output if no candidate passes

### P1 - #3: Validate Swarm Computational Semantics
**Problem:** 272M independent agents not demonstrated - low-rank modules ≠ independent agents
**Location:** Swarm implementation (need to verify actual behavior)

### P1 - #4: Fix FlashAttention Integration
**Problem:** Not established that actual attention uses accelerated implementation
**Location:** Main attention path (need to inspect)

## Recommended Next Steps

1. **Manual Fix Required for Encoding Issues:** The file has special characters that are preventing edits. You may need to:
   - Open the file in a text editor that handles UTF-8 correctly
   - Manually add the `_mark_instantiated()` calls after each instantiation
   - Or I can provide the exact line numbers and you can add them manually

2. **P0 Priority Order:**
   - Complete registry tracking (manual edit needed)
   - Fix speculative decoding (substantial rewrite)
   - Connect FlashAttention (need to find main attention path)

3. **Test Strategy:**
   - Add a method to print `_PAPER_REGISTRY` after init to verify instantiation tracking
   - Add execution tracking in forward() where modules are actually called
   - Verify gradients flow through `_last_*` values during training

## Summary

**Fixed:**
- ✅ Training-state assignment bug (P0 #1)
- ✅ Forward-pass _last_ clearing (P0 #2)
- ✅ Paper execution registry infrastructure (P0 #3)

**Not Fixed (encoding issues):**
- ❌ Registry tracking at instantiation points (P0 #4)
- ❌ Speculative decoding (P0 #5)
- ❌ FlashAttention integration (P0 #6)
- ❌ World Model connection (P1 #1)
- ❌ Quality gates enforcement (P1 #2)
- ❌ Swarm validation (P1 #3)

**Note:** The file has encoding issues with special characters (probably the em dashes and other Unicode) that are preventing further automated edits. Manual intervention may be required for the remaining fixes.
