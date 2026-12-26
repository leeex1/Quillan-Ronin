"""Seed core binding (JD direction 2026-12-25).

JD design: identity = IDENTITY.md, council = council roster,
knowledge = research / emotional-intelligence knowledge folders.
Seed core architecture + knowledge + council are inseparable; the
core binds only as a seed, never as a prompt simplification and
never by distillation (lossy -- JD rejects it).

Audit finding this fixes: before this module there was NO core-bind
mechanism in the build copy. Identity existed only as a name-spelling
logit circuit (quillan_handwritten_identity, default OFF), the roster
only as pull priors (CANONICAL_ROSTER / handwritten council), and
knowledge folders were not read by the model at all.

Mechanism (hand-coded WSP style, deterministic, no training):
each source text is feature-hashed (word -> sha256 -> index+sign)
into a ternary {-1,0,+1} seed vector of model width. Three seed
organs are bound as buffers (not parameters, not learned):
  throne_seed    -- from IDENTITY.md (Quillan, Tier 1 judge)
  council_seeds  -- [34, D], one per roster member (name+cluster+lobe)
  knowledge_seed -- aggregate of knowledge/EI folder texts
  style_seed     -- voice/style JSON template (JD Dec 25: style JSON
                    was turned into a mermaid chart in IDENTITY.md
                    L7593; original recovered verbatim from
                    Masterfile L185245 "Style and Tone (Structured
                    JSON Template)", saved as quillan_style_tone.json
                    beside this module; MRMAIS chart = that mermaid
                    rendering, same content, JSON is source)
Forward adds alpha * (throne + knowledge + pull-weighted council)
at intake, train and eval identically. Rebinding different identity
text changes the buffer and therefore the output -- identity is in
the weights path, not in a prompt. A manifest records every source
file with sha256 + byte count so the denominator is auditable and
source drift is detectable (verify_manifest).

Default construction (shell fix 2026-12-25): knowledge_seed is
NONZERO by default from CANONICAL_KNOWLEDGE_TEXT, a bundled digest
of the knowledge/EI foundation domains, hashed in-module -- no file
IO at import and no heavy folder walk at construction (the real
foundation is ~166 files / ~23 MB and machine-dependent, which
would make the default seed non-reproducible across hosts).
bind_from_sources() with real folders overrides the bundled digest
and records the full hashed manifest; bind_from_known_sources() is
the explicit opt-in lazy path to the known repo folders, falling
back to the bundled digest when they are absent.

Caveat, declared: feature hashing binds *which* identity/knowledge
set the model carries and makes it causally active in forward; it
does not by itself teach the content. Content learning remains the
merge/training lane. No CE claim is made here.
"""
import hashlib
import json
import os
import re

import torch
import torch.nn as nn

_WORD = re.compile(r"[a-z0-9][a-z0-9_\-]*")
_TEXT_SUFFIXES = (".md", ".txt", ".py", ".json", ".yaml", ".yml")

# Built-in canonical identity seed text so the binding is active at
# init without file access; bind_from_sources() replaces it with the
# real IDENTITY.md + knowledge folders and records the manifest.
CANONICAL_IDENTITY_TEXT = (
    "Quillan-Ronin digital human proxy architected by CrashOverrideX "
    "council architecture Tier 1 Quillan judge Tier 2 council C1 C34 "
    "Tier 3 swarms dense pull prism diffusion reasoning ternary "
    "rectitude honor loyalty truth bushido ronin"
)

# Recovered style/tone JSON ships beside this module; fall back to a
# canonical summary string if the asset is absent.
_STYLE_JSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "quillan_style_tone.json")
CANONICAL_STYLE_TEXT = (
    "Quillan Tone clarity depth adaptability holistic never fragmented "
    "adaptive fluid transparent depth-driven professional vibrant honest "
    "truthful contextually precise layered complex unfiltered semiotic "
    "clarity meta-linguistic awareness user-aligned ethically grounded"
)


# Bundled canonical knowledge digest (shell fix 2026-12-25).
# Domain vocabulary of the real knowledge/EI foundation
# (quillan-sync-verify "02 - Knowledge Foundation": Quillan Knowledge
# files + knowledge/canonical, incl. "22-Emotional Intelligence and
# Social Skills"), distilled as a *digest text* -- not the folders
# themselves. Deterministic on every host, zero IO. The real folders
# override it via bind_from_sources(); this digest only guarantees
# the default construction never carries a zero knowledge organ.
CANONICAL_KNOWLEDGE_TEXT = (
    "knowledge foundation architecture flowchart persona manifest "
    "drift synthetic epistemology truth calibration ethical paradox "
    "engine moral arbitration user cognition mapping emergent goal "
    "formation continual learning novelty explorer emotional "
    "intelligence social skills empathy affect resonance solace "
    "creativity innovation explainability transparency human computer "
    "interaction user experience qualia consciousness subjective "
    "experience operational manual multi agent collective intelligence "
    "social simulation recursive introspection meta cognitive self "
    "modeling convergence reasoning breakthrough detection prime "
    "covenant codex formulas research diffusion ternary council prism "
    "dense pull swarm deliberation gates logic ethics clarity paradox "
    "shepherd warden nullion logos vir harmonia astra metasynth "
    "memory lineage ecosystem bootstrap vault index canonical "
    "reasoning synthesis analysis evidence verification grounding "
    "language semiotics communication strategy foresight philosophy "
    "depth rigor structure schema calculus engineering constraints "
    "aesthetics rhythm narrative architecture data topology routing"
)
CANONICAL_KNOWLEDGE_SHA256 = hashlib.sha256(
    CANONICAL_KNOWLEDGE_TEXT.encode("utf-8")).hexdigest()
_BUNDLED_KNOWLEDGE_PATH = \
    "<bundled:quillan_seed_bind.CANONICAL_KNOWLEDGE_TEXT>"


def bundled_knowledge_manifest():
    """Manifest for the bundled digest alone (denominator = 1 entry),
    verifiable via verify_manifest() without any file access."""
    n = len(CANONICAL_KNOWLEDGE_TEXT.encode("utf-8"))
    return {
        "entries": [{
            "role": "knowledge", "path": _BUNDLED_KNOWLEDGE_PATH,
            "sha256": CANONICAL_KNOWLEDGE_SHA256, "bytes": n,
            "bound": True, "bundled": True,
            "source": "bundled_canonical",
        }],
        "total_files": 1, "bound_files": 1, "skipped_files": 0,
        "total_bytes": n, "bound_bytes": n,
        "knowledge_source": "bundled_canonical",
    }


def known_knowledge_dirs(root=None):
    """Existing known knowledge/EI folders (existence check only --
    no walk, no read). Explicit opt-in for bind_from_known_sources;
    never used at import or default construction."""
    if root:
        cands = [os.path.join(root, "02 - Knowledge Foundation")]
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        cands = [
            os.path.join(here, "..", "..", "quillan-sync-verify",
                         "02 - Knowledge Foundation"),
            os.path.expanduser(os.path.join(
                "~", "workspace", "quillan-sync-verify",
                "02 - Knowledge Foundation")),
        ]
    out = []
    for c in cands:
        c = os.path.normpath(c)
        if os.path.isdir(c) and c not in out:
            out.append(c)
    return out


# JD Dec 25: Quillan is multi-voiced -- favorite authors distilled
# into custom Quillan personas, each with own tone/style. The seven
# author_contributions voices in the recovered style JSON (template
# folder: 05 - Creative Works/Media Template/Tone and style
# Template.md carries the same JSON variants).
VOICE_PERSONAS = (
    "Quillan-Lyraea", "Quillan-Kaelos", "Quillan-Xylara",
    "Quillan-Lyrien", "Quillan-Lucien",
    "Quillan-Thaddeus & Quillan-Voss", "Quillan-Lenore",
)

# JD Dec 25: voices combined DYNAMICALLY, not mean-blended. Each
# author persona is hand-mapped to the council members whose domain
# it voices (from the style JSON elements/descriptions); council
# pull over those members raises that voice. Context (intake hidden
# state) also shifts the blend via cosine to each voice seed.
# Declared hand-coded affinity, not learned, no CE claim.
VOICE_COUNCIL_AFFINITY = {
    # creative synthesis / dynamic recombination
    "Quillan-Lyraea": ("C8-METASYNTH", "C1-ASTRA", "C22-AURELION"),
    # structural rigor / logical precision
    "Quillan-Kaelos": ("C7-LOGOS", "C24-SCHEMA", "C28-CALCULUS"),
    # empathetic resonance / user alignment
    "Quillan-Xylara": ("C3-SOLACE", "C9-AETHER", "C11-HARMONIA"),
    # ethical grounding / moral arbitration
    "Quillan-Lyrien": ("C2-VIR", "C13-WARDEN", "C18-SHEPHERD"),
    # meta-linguistic / communication architecture
    "Quillan-Lucien": ("C16-VOXUM", "C33-TYPIST", "C15-LUMINARIS"),
    # strategic foresight / innovation catalysis
    "Quillan-Thaddeus & Quillan-Voss": (
        "C12-SOPHIAE", "C21-ARCHON", "C25-PROMETHEUS"),
    # depth / philosophical rigor
    "Quillan-Lenore": ("C17-NULLION", "C6-OMNIS", "C32-AEON"),
}


def parse_voice_personas(style_text):
    """Return {voice_name: text} from style JSON author_contributions;
    empty dict if text is not that JSON."""
    try:
        d = json.loads(style_text)
        contrib = d["Quillan_Tone"]["author_contributions"]
    except Exception:
        return {}
    out = {}
    for name, spec in contrib.items():
        parts = [name, str(spec.get("description", ""))]
        parts += [str(e) for e in spec.get("elements", [])]
        out[name] = " ".join(parts)
    return out


def load_style_text(path=None):
    p = path or _STYLE_JSON_PATH
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    return CANONICAL_STYLE_TEXT


def text_to_ternary_seed(text, dim):
    """Deterministic ternary seed vector from text. [dim] float32,
    values in {-1,0,+1}/sqrt(dim) (unit-ish RMS)."""
    dim = int(dim)
    if dim <= 0:
        raise ValueError(f"dim must be > 0, got {dim}")
    acc = torch.zeros(dim, dtype=torch.float64, device="cpu")  # meta-safe
    words = _WORD.findall(str(text).lower())
    if not words:
        raise ValueError("seed text has no words")
    for w in words:
        h = hashlib.sha256(w.encode("utf-8")).digest()
        idx = int.from_bytes(h[:8], "little") % dim
        sign = 1.0 if h[8] & 1 else -1.0
        acc[idx] += sign
    # Ternarize: keep sign where |acc| exceeds the median nonzero
    # magnitude; the rest is 0 (sparsity, ternary canon).
    nz = acc[acc != 0].abs()
    if nz.numel() == 0:
        raise ValueError("seed accumulation empty")
    thresh = nz.median()
    seed = torch.where(acc.abs() > thresh, torch.sign(acc),
                       torch.zeros_like(acc))
    if seed.abs().sum() == 0:  # degenerate: all equal magnitude
        seed = torch.sign(acc)
    return (seed / (dim ** 0.5)).float()


def _hash_file(path):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def collect_sources(identity_path=None, knowledge_dirs=()):
    """Walk sources; return (manifest, identity_text, knowledge_texts).

    Manifest denominator counts EVERY file found; text files are
    bound, non-text files are recorded as skipped (never silent).
    """
    entries = []
    identity_text = None
    knowledge_texts = []

    def add(role, path):
        sha, n = _hash_file(path)
        is_text = path.lower().endswith(_TEXT_SUFFIXES)
        entries.append({"role": role, "path": path, "sha256": sha,
                        "bytes": n, "bound": bool(is_text)})
        if not is_text:
            return None
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    if identity_path:
        if not os.path.isfile(identity_path):
            raise FileNotFoundError(f"identity source missing: {identity_path}")
        identity_text = add("identity", identity_path)
    for d in knowledge_dirs or ():
        if not os.path.isdir(d):
            raise FileNotFoundError(f"knowledge dir missing: {d}")
        for dp, dn, fn in os.walk(d):
            dn[:] = [x for x in dn if x != ".git"]
            for name in sorted(fn):
                t = add("knowledge", os.path.join(dp, name))
                if t:
                    knowledge_texts.append(t)
    manifest = {
        "entries": entries,
        "total_files": len(entries),
        "bound_files": sum(1 for e in entries if e["bound"]),
        "skipped_files": sum(1 for e in entries if not e["bound"]),
        "total_bytes": sum(e["bytes"] for e in entries),
        "bound_bytes": sum(e["bytes"] for e in entries if e["bound"]),
    }
    return manifest, identity_text, knowledge_texts


def verify_manifest(manifest):
    """Return list of drifted/missing paths (empty = sources intact)."""
    drift = []
    for e in manifest["entries"]:
        if e.get("bundled"):
            # Bundled digest: verify against the in-module text.
            if e.get("sha256") != CANONICAL_KNOWLEDGE_SHA256:
                drift.append(e["path"])
            continue
        if not os.path.isfile(e["path"]):
            drift.append(e["path"])
            continue
        sha, _ = _hash_file(e["path"])
        if sha != e["sha256"]:
            drift.append(e["path"])
    return drift


class SeedBinding(nn.Module):
    """Bound seed organs. Buffers only -- zero parameters."""

    def __init__(self, dim, n_experts=34, alpha=0.1, roster=None):
        super().__init__()
        self.dim = int(dim)
        self.n_experts = int(n_experts)
        self.alpha = float(alpha)
        self.register_buffer("throne_seed", torch.zeros(self.dim))
        self.register_buffer("knowledge_seed", torch.zeros(self.dim))
        self.register_buffer("style_seed", torch.zeros(self.dim))
        # Multi-voiced tone: one seed per author persona.
        self.voice_names = list(VOICE_PERSONAS)
        self.register_buffer(
            "voice_seeds", torch.zeros(len(VOICE_PERSONAS), self.dim))
        self.register_buffer(
            "council_seeds", torch.zeros(self.n_experts, self.dim))
        # [34,7] hand-coded voice<->council affinity (dynamic blend)
        self.register_buffer(
            "voice_council_affinity",
            torch.zeros(self.n_experts, len(VOICE_PERSONAS)))
        self.register_buffer("bound", torch.zeros((), dtype=torch.bool))
        self.manifest = None
        # "bundled_canonical" | "provided" | "sources" | "none"
        self.knowledge_source = "none"
        if roster:
            # Default construction: bundled knowledge digest bound
            # (nonzero), no folder IO. bind_from_sources overrides.
            self.bind(CANONICAL_IDENTITY_TEXT, roster, ())
        else:
            # Roster-less construction still carries the bundled
            # knowledge organ (nonzero); forward stays inert until
            # a roster bind sets `bound`.
            with torch.no_grad():
                self.knowledge_seed.copy_(text_to_ternary_seed(
                    CANONICAL_KNOWLEDGE_TEXT, self.dim))
            self.knowledge_source = "bundled_canonical"
            self.manifest = bundled_knowledge_manifest()

    def bind(self, identity_text, roster, knowledge_texts=(),
             style_text=None, use_bundled_knowledge=True):
        """Bind seed from texts. roster: sequence of tuples/strings,
        one per council member (name, cluster, lobe, ...).

        Knowledge: explicit knowledge_texts win. Empty texts fall
        back to the bundled canonical digest (nonzero) unless
        use_bundled_knowledge=False, the explicit opt-out that
        zeroes knowledge_seed. A rebind therefore never silently
        drops the knowledge organ to zero."""
        if len(roster) != self.n_experts:
            raise ValueError(
                f"roster {len(roster)} != n_experts {self.n_experts}")
        with torch.no_grad():
            self.throne_seed.copy_(
                text_to_ternary_seed(identity_text, self.dim))
            for i, entry in enumerate(roster):
                text = " ".join(str(x) for x in entry) \
                    if isinstance(entry, (tuple, list)) else str(entry)
                self.council_seeds[i].copy_(
                    text_to_ternary_seed(text, self.dim))
            _bundled = not knowledge_texts and use_bundled_knowledge
            if _bundled:
                knowledge_texts = (CANONICAL_KNOWLEDGE_TEXT,)
            if knowledge_texts:
                agg = torch.zeros(self.dim, device="cpu")  # meta-safe
                for t in knowledge_texts:
                    agg += text_to_ternary_seed(t, self.dim)
                # Re-ternarize the aggregate.
                nz = agg[agg != 0].abs()
                thresh = nz.median() if nz.numel() else 0.0
                agg = torch.where(agg.abs() > thresh, torch.sign(agg),
                                  torch.zeros_like(agg))
                if agg.abs().sum() == 0:
                    agg = torch.sign(
                        sum(text_to_ternary_seed(t, self.dim)
                            for t in knowledge_texts))
                self.knowledge_seed.copy_(agg / (self.dim ** 0.5))
            else:
                self.knowledge_seed.zero_()
            self.knowledge_source = (
                "bundled_canonical" if _bundled else
                "provided" if knowledge_texts else "none")
            if _bundled:
                self.manifest = bundled_knowledge_manifest()
            _style = style_text if style_text is not None \
                else load_style_text()
            self.style_seed.copy_(text_to_ternary_seed(_style, self.dim))
            voices = parse_voice_personas(_style)
            for i, name in enumerate(self.voice_names):
                if name in voices:
                    self.voice_seeds[i].copy_(text_to_ternary_seed(
                        voices[name], self.dim))
                else:
                    self.voice_seeds[i].zero_()
            names = [str(e[0]) if isinstance(e, (tuple, list))
                     else str(e) for e in roster]
            self.voice_council_affinity.zero_()
            for j, vname in enumerate(self.voice_names):
                for member in VOICE_COUNCIL_AFFINITY.get(vname, ()):
                    if member in names:
                        self.voice_council_affinity[
                            names.index(member), j] = 1.0
            self.bound.fill_(True)
        return self

    def bind_from_sources(self, identity_path, knowledge_dirs, roster,
                          style_path=None):
        manifest, identity_text, knowledge_texts = collect_sources(
            identity_path, knowledge_dirs)
        if identity_text is None:
            raise ValueError("identity source produced no text")
        # Style JSON joins the manifest denominator when given a path;
        # default is the recovered quillan_style_tone.json asset.
        style_text = load_style_text(style_path)
        sp = style_path or _STYLE_JSON_PATH
        if os.path.isfile(sp):
            sha, n = _hash_file(sp)
            manifest["entries"].append(
                {"role": "style", "path": sp, "sha256": sha,
                 "bytes": n, "bound": True})
            manifest["total_files"] += 1
            manifest["bound_files"] += 1
            manifest["total_bytes"] += n
            manifest["bound_bytes"] += n
        # Explicit knowledge_dirs are the real override: if they
        # yield no text the seed zeroes and the manifest shows why
        # (bundled digest must not mask an empty real bind). No
        # dirs at all = identity-only bind, bundled knowledge kept.
        self.bind(identity_text, roster, knowledge_texts,
                  style_text=style_text,
                  use_bundled_knowledge=not knowledge_dirs)
        if knowledge_texts:
            self.knowledge_source = "sources"
        manifest["knowledge_source"] = self.knowledge_source
        self.manifest = manifest
        return manifest

    def bind_from_known_sources(self, roster, identity_path=None,
                                root=None, style_path=None):
        """Explicit lazy bind from the known repo knowledge folders.
        Graceful fallback: folders absent -> bundled digest bind
        (nonzero, manifest says bundled_canonical). Identity defaults
        to ~/IDENTITY.md when present, else canonical identity text.
        This is the ONLY path that walks the real folders, and only
        when called -- never at import or default construction."""
        dirs = known_knowledge_dirs(root)
        ident = identity_path or os.path.expanduser("~/IDENTITY.md")
        if dirs and os.path.isfile(ident):
            return self.bind_from_sources(ident, dirs, roster,
                                          style_path=style_path)
        if dirs:
            manifest, _, knowledge_texts = collect_sources(None, dirs)
            self.bind(CANONICAL_IDENTITY_TEXT, roster, knowledge_texts)
            self.knowledge_source = "sources"
            manifest["knowledge_source"] = "sources"
            self.manifest = manifest
            return manifest
        self.bind(CANONICAL_IDENTITY_TEXT, roster, ())
        return self.manifest

    def unbind(self):
        with torch.no_grad():
            self.throne_seed.zero_()
            self.knowledge_seed.zero_()
            self.style_seed.zero_()
            self.voice_seeds.zero_()
            self.council_seeds.zero_()
            self.voice_council_affinity.zero_()
            self.bound.fill_(False)
        self.manifest = None
        self.knowledge_source = "none"
        return self

    def _normalize_pull(self, pull, batch=None, seq=None):
        """Normalize council pull to [34] or [B,34] float32 on the
        seed device. Accepted: [34], [B,34], [B,T,34] (mean over T),
        [B*T,34] when batch+seq identify the flattening (the MoE
        _last_pull shape). Anything else is a loud ValueError --
        never a silent broadcast."""
        if pull is None:
            return None
        p = pull.float().to(self.council_seeds.device)
        if p.dim() == 3:
            if p.shape[-1] != self.n_experts:
                raise ValueError(
                    f"pull last dim {p.shape[-1]} != {self.n_experts}")
            p = p.mean(dim=1)  # [B,T,34] -> [B,34]
        elif p.dim() == 2:
            if p.shape[-1] != self.n_experts:
                raise ValueError(
                    f"pull last dim {p.shape[-1]} != {self.n_experts}")
            if (batch is not None and seq is not None and seq > 1
                    and p.shape[0] == batch * seq
                    and p.shape[0] != batch):
                p = p.view(batch, seq, self.n_experts).mean(dim=1)
        elif p.dim() == 1:
            if p.shape[-1] != self.n_experts:
                raise ValueError(
                    f"pull last dim {p.shape[-1]} != {self.n_experts}")
        else:
            raise ValueError(
                f"pull must be [34], [B,34] or [B,T,34], "
                f"got shape {tuple(p.shape)}")
        if batch is not None and p.dim() == 2 and p.shape[0] != batch:
            raise ValueError(
                f"pull batch {p.shape[0]} != context batch {batch}")
        return p

    def dynamic_voice_weights(self, context=None, pull=None,
                              context_scale=4.0, pull_scale=4.0,
                              floor=0.1):
        """Dynamic multi-voice blend weights [7] or [B,7] (JD Dec25:
        combined dynamically, never a fixed mean).

        logits = context_scale * cos(context, voice_seed)
               + pull_scale * (pull @ voice_council_affinity)
        softmax, then mixed with `floor` uniform so every voice
        stays present (combined, never fragmented to one voice).
        context: [D], [B,D] or [B,T,D]; pull: [34], [B,34] or
        [B,T,34]. A single [34] pull broadcasts over a batched
        context. Neither given -> uniform (the only mean case)."""
        import torch.nn.functional as F
        batch = None
        single = True
        logits = None
        if context is not None:
            c = context.float().to(self.voice_seeds.device)
            if c.dim() == 3:
                batch = c.shape[0]
                c = c.mean(dim=1)
            elif c.dim() == 2:
                batch = c.shape[0]
            elif c.dim() == 1:
                c = c.unsqueeze(0)
            else:
                raise ValueError(
                    f"context must be [D], [B,D] or [B,T,D], "
                    f"got shape {tuple(c.shape)}")
            if c.shape[-1] != self.dim:
                raise ValueError(
                    f"context last dim {c.shape[-1]} != {self.dim}")
            if batch is not None:
                single = False
            cos = F.cosine_similarity(
                c.unsqueeze(1), self.voice_seeds.float().unsqueeze(0),
                dim=-1)  # [B,7] (B=1 for single context)
            logits = context_scale * cos
        p = self._normalize_pull(pull, batch=batch)
        if p is not None:
            if p.dim() == 2:
                single = False
            aff = p @ self.voice_council_affinity.float()  # [7]/[B,7]
            aff = aff / aff.sum(dim=-1, keepdim=True).clamp_min(1e-9) \
                * len(self.voice_names)
            term = pull_scale * (aff - 1.0)
            if logits is None:
                logits = term.unsqueeze(0) if term.dim() == 1 else term
            else:
                # [34] pull -> term [7] broadcasts over context batch;
                # [B,34] pull -> term [B,7] must match (checked in
                # _normalize_pull when context batch is known).
                logits = logits + term
        if logits is None:
            return torch.full((len(self.voice_names),),
                              1.0 / len(self.voice_names),
                              device=self.voice_seeds.device)
        w = torch.softmax(logits, dim=-1)
        w = (1.0 - floor) * w + floor / len(self.voice_names)
        return w[0] if single else w

    def seed_vector(self, pull=None, voice_weights=None, context=None):
        """Combined seed [D], or [B,D] when pull/context is batched.
        voice_weights explicit override; default is the DYNAMIC
        blend from context + council pull (not the mean). Pull
        shapes as in dynamic_voice_weights; pull=None uses the
        council mean for the council term only (voices still
        dynamic from context)."""
        batch = None
        if context is not None and context.dim() >= 2:
            batch = context.shape[0]
        p = self._normalize_pull(pull, batch=batch)
        if p is not None and p.dim() == 2:
            batch = p.shape[0]
        if voice_weights is None:
            voice_weights = self.dynamic_voice_weights(
                context=context, pull=p)
        voice_weights = voice_weights.float().to(
            self.voice_seeds.device)
        if voice_weights.shape[-1] != len(self.voice_names):
            raise ValueError(
                f"voice_weights last dim {voice_weights.shape[-1]} "
                f"!= {len(self.voice_names)}")
        voice = voice_weights @ self.voice_seeds.float()  # [D]/[B,D]
        base = self.throne_seed + self.knowledge_seed \
            + self.style_seed + voice
        if p is None:
            return base + self.council_seeds.mean(dim=0)
        # [34] -> [D] (broadcasts over batched base); [B,34] -> [B,D]
        return base + p @ self.council_seeds.float()

    def forward(self, x, pull=None):
        """Add alpha * seed to intake hidden state x.

        Clean API for main-model wiring:
          x:    [D], [B,D] or [B,T,D] hidden state (context for the
                dynamic voice blend; per-sample mean over T)
          pull: None, [34], [B,34], [B,T,34], or flattened
                [B*T,34] council pull. When given, voices blend
                dynamically from pull (+context) and the council
                term is pull-weighted -- never the mean. When None,
                voices still blend dynamically from x context.
        Train and eval identical. Unbound (roster-less / unbind())
        is the identity. Shape of x is preserved exactly."""
        if not bool(self.bound):
            return x
        if x.dim() not in (1, 2, 3) or x.shape[-1] != self.dim:
            raise ValueError(
                f"x must be [D], [B,D] or [B,T,D] with D={self.dim}, "
                f"got shape {tuple(x.shape)}")
        batch = x.shape[0] if x.dim() >= 2 else None
        seq = x.shape[1] if x.dim() == 3 else None
        p = self._normalize_pull(pull, batch=batch, seq=seq)
        seed = self.seed_vector(pull=p, context=x).to(dtype=x.dtype)
        if x.dim() == 3 and seed.dim() == 2:
            seed = seed.unsqueeze(1)  # [B,1,D] over T
        # x [D]/[B,D]: seed [D]/[B,D] aligns directly; a single
        # [34] pull with batched x gives seed [B,D] via context.
        return x + self.alpha * seed
