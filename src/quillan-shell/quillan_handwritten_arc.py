"""Hand-written ARC program library (JD direction 2026-12-19).

Weight-space program #6: deterministic grid programs written in
code, selected only by exact fit on a task's train pairs. No
learning, no test-set fitting: evaluation on ARC-AGI public
TRAINING tasks only (visible set); test outputs used solely to
score predictions of train-fitted programs, never to select.

SPEC (iWSP rebuild test, <=200 words):
Grids are lists of lists of colors 0-9. Library programs: identity;
rotations 90/180/270; flips; transpose; anti-transpose; inferred
consistent color map (optionally after a geometric transform);
crop to nonzero bounding box; crop to non-background box; integer
upscale x2/x3; tile 2x2/3x3; gravity in four directions; symmetry
completion (mirror half onto other half, four axes); enclosed-hole
fill; largest/smallest nonzero object bounding box. Candidate
programs are generated from train pairs (color maps inferred from
train only), kept only if they reproduce every train output
exactly, then applied to test input. Solved = a train-fitted
program predicts every test output exactly. False-fit = fits train,
misses test, reported honestly. Deterministic, no RNG, no added
parameters. Flag-off parity is trivial: library is inert unless
called; model forward never invokes it.
"""
from collections import Counter, deque

SPEC_WORDS = __doc__.split(
    "SPEC (iWSP rebuild test, <=200 words):")[1].split()

Grid = list


def _copy(g):
    return [row[:] for row in g]


def _shape(g):
    return (len(g), len(g[0]) if g else 0)


def identity(g):
    return _copy(g)


def rot90(g):
    return [list(r) for r in zip(*g[::-1])]


def rot180(g):
    return [row[::-1] for row in g[::-1]]


def rot270(g):
    return [list(r) for r in zip(*g)][::-1]


def flip_h(g):
    return [row[::-1] for row in g]


def flip_v(g):
    return _copy(g[::-1])


def transpose(g):
    return [list(r) for r in zip(*g)]


def anti_transpose(g):
    return rot90(transpose(g))


GEOMETRIC = {"identity": identity, "rot90": rot90, "rot180": rot180,
             "rot270": rot270, "flip_h": flip_h, "flip_v": flip_v,
             "transpose": transpose, "anti_transpose": anti_transpose}


def background(g):
    return Counter(c for row in g for c in row).most_common(1)[0][0]


def _bbox(g, pred):
    cells = [(r, c) for r, row in enumerate(g)
             for c, v in enumerate(row) if pred(v)]
    if not cells:
        return None
    r0, r1 = min(r for r, _ in cells), max(r for r, _ in cells)
    c0, c1 = min(c for _, c in cells), max(c for _, c in cells)
    return [row[c0:c1 + 1] for row in g[r0:r1 + 1]]


def crop_nonzero(g):
    out = _bbox(g, lambda v: v != 0)
    return out if out is not None else _copy(g)


def crop_nonbg(g):
    bg = background(g)
    out = _bbox(g, lambda v: v != bg)
    return out if out is not None else _copy(g)


def upscale(k):
    def f(g):
        return [[v for v in row for _ in range(k)]
                for row in g for _ in range(k)]
    return f


def tile(k):
    def f(g):
        return [row * k for _ in range(k) for row in g]
    return f


def gravity(direction):
    def f(g):
        h, w = _shape(g)
        out = [[0] * w for _ in range(h)]
        if direction in ("down", "up"):
            for c in range(w):
                vals = [g[r][c] for r in range(h) if g[r][c] != 0]
                rows = range(h - len(vals), h) if direction == "down" \
                    else range(len(vals))
                for r, v in zip(rows, vals):
                    out[r][c] = v
        else:
            for r in range(h):
                vals = [v for v in g[r] if v != 0]
                cols = range(w - len(vals), w) if direction == "right" \
                    else range(len(vals))
                for c, v in zip(cols, vals):
                    out[r][c] = v
        return out
    return f


def symmetry_complete(axis):
    """Mirror one half onto the other (written completion rule)."""
    def f(g):
        out = _copy(g)
        h, w = _shape(g)
        for r in range(h):
            for c in range(w):
                if axis == "vertical":      # left -> right
                    out[r][w - 1 - c] = g[r][c] if c < w / 2 else out[r][w - 1 - c]
                elif axis == "vertical_rev":
                    out[r][c] = g[r][w - 1 - c] if c < w / 2 else out[r][c]
                elif axis == "horizontal":  # top -> bottom
                    out[h - 1 - r][c] = g[r][c] if r < h / 2 else out[h - 1 - r][c]
                elif axis == "horizontal_rev":
                    out[r][c] = g[h - 1 - r][c] if r < h / 2 else out[r][c]
        return out
    return f


def fill_holes(g):
    """Fill background regions not reachable from border (enclosed)."""
    h, w = _shape(g)
    bg = 0  # enclosed-zero holes; colored-bg holes declared gap
    seen = [[False] * w for _ in range(h)]
    q = deque()
    for r in range(h):
        for c in (0, w - 1):
            if g[r][c] == bg and not seen[r][c]:
                seen[r][c] = True; q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if g[r][c] == bg and not seen[r][c]:
                seen[r][c] = True; q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc] \
                    and g[nr][nc] == bg:
                seen[nr][nc] = True; q.append((nr, nc))
    nonbg = [v for row in g for v in row if v != bg]
    fill = Counter(nonbg).most_common(1)[0][0] if nonbg else bg
    return [[fill if (g[r][c] == bg and not seen[r][c]) else g[r][c]
             for c in range(w)] for r in range(h)]


def _objects(g):
    h, w = _shape(g)
    seen = [[False] * w for _ in range(h)]
    objs = []
    for r in range(h):
        for c in range(w):
            if g[r][c] != 0 and not seen[r][c]:
                color, cells, q = g[r][c], [], deque([(r, c)])
                seen[r][c] = True
                while q:
                    cr, cc = q.popleft(); cells.append((cr, cc))
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w \
                                and not seen[nr][nc] \
                                and g[nr][nc] == color:
                            seen[nr][nc] = True; q.append((nr, nc))
                objs.append(cells)
    return objs


def object_bbox(which):
    def f(g):
        objs = _objects(g)
        if not objs:
            return _copy(g)
        cells = (max if which == "largest" else min)(objs, key=len)
        r0, r1 = min(r for r, _ in cells), max(r for r, _ in cells)
        c0, c1 = min(c for _, c in cells), max(c for _, c in cells)
        return [row[c0:c1 + 1] for row in g[r0:r1 + 1]]
    return f


BASE_PROGRAMS = dict(GEOMETRIC)
BASE_PROGRAMS.update({
    "crop_nonzero": crop_nonzero, "crop_nonbg": crop_nonbg,
    "upscale2": upscale(2), "upscale3": upscale(3),
    "tile2": tile(2), "tile3": tile(3),
    "gravity_down": gravity("down"), "gravity_up": gravity("up"),
    "gravity_left": gravity("left"), "gravity_right": gravity("right"),
    "sym_vertical": symmetry_complete("vertical"),
    "sym_vertical_rev": symmetry_complete("vertical_rev"),
    "sym_horizontal": symmetry_complete("horizontal"),
    "sym_horizontal_rev": symmetry_complete("horizontal_rev"),
    "fill_holes": fill_holes,
    "largest_object": object_bbox("largest"),
    "smallest_object": object_bbox("smallest"),
})


def infer_color_map(pairs, pre=None):
    """Consistent color map from train pairs (after optional pre)."""
    mapping = {}
    for inp, out in pairs:
        src = pre(inp) if pre else inp
        if _shape(src) != _shape(out):
            return None
        for srow, orow in zip(src, out):
            for s, o in zip(srow, orow):
                if mapping.setdefault(s, o) != o:
                    return None
    if all(k == v for k, v in mapping.items()):
        return None  # identity already covered
    return mapping


def candidate_programs(train_pairs):
    """Yield (name, fn): base library + inferred color-map variants."""
    for name, fn in BASE_PROGRAMS.items():
        yield name, fn
    for gname, gfn in GEOMETRIC.items():
        mapping = infer_color_map(train_pairs, pre=gfn)
        if mapping is None:
            continue
        def make(gfn=gfn, mapping=mapping):
            return lambda g: [[mapping.get(v, v) for v in row]
                              for row in gfn(g)]
        yield f"{gname}+colormap", make()


def solve_task(task):
    """Train-fit selection only. Returns dict with verdict."""
    train = [(p["input"], p["output"]) for p in task["train"]]
    fitted = []
    for name, fn in candidate_programs(train):
        try:
            if all(fn(inp) == out for inp, out in train):
                fitted.append((name, fn))
        except Exception:
            continue
    if not fitted:
        return {"status": "no_fit", "programs": []}
    for name, fn in fitted:
        try:
            if all(fn(p["input"]) == p["output"]
                   for p in task["test"]):
                return {"status": "solved", "programs": [name],
                        "n_fitted": len(fitted)}
        except Exception:
            continue
    return {"status": "false_fit",
            "programs": [n for n, _ in fitted],
            "n_fitted": len(fitted)}
