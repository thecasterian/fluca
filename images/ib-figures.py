"""Generate the ghost-cell immersed-boundary figures of THEORY_GUIDE.md.

Usage: python3 images/ib-figures.py images
The classification, image point and fit-node selection follow the rules in the guide.
"""
import math
import sys

INK = "#212529"
GRID = "#d5dbe1"
BODY_FILL = "#dbe7f3"
BODY_EDGE = "#1c3d5a"
FLUID = "#8a96a3"
GHOST = "#e8590c"
SOLID = "#1c3d5a"
FIT = "#2f9e44"
ACCENT = "#7048e8"
FONT = 'font-family="Helvetica, Arial, sans-serif"'


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def add(self, s):
        self.items.append(s)

    def line(self, x1, y1, x2, y2, color, width=1.0, dash=None, marker=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#{marker})"' if marker else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{d}{m}/>')

    def text(self, x, y, body, size=15, anchor="start", color=INK, weight="normal"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" {FONT} font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{body}</text>')

    def write(self, path):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
                f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n'
                '<defs>'
                f'<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
                f'<marker id="arrA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{ACCENT}"/></marker>'
                '</defs>\n')
        with open(path, "w") as f:
            f.write(head + "\n".join(self.items) + "\n</svg>\n")


def vec(name, sub, size=15, color=INK):
    """A bold vector symbol with a subscript, as SVG tspans."""
    return (f'<tspan font-weight="bold" fill="{color}">{name}</tspan>'
            f'<tspan font-size="{size * 0.7:.1f}" dy="4" fill="{color}">{sub}</tspan><tspan dy="-4">\u200a</tspan>')


class Grid:
    """Cells of unit width; cell (i, j) has its center at (i + 0.5, j + 0.5)."""

    def __init__(self, nx, ny, cx, cy, r):
        self.nx, self.ny, self.c, self.r = nx, ny, (cx, cy), r

    def phi(self, i, j):
        return math.hypot(i + 0.5 - self.c[0], j + 0.5 - self.c[1]) - self.r

    def inside(self, i, j):
        return 0 <= i < self.nx and 0 <= j < self.ny

    def kind(self, i, j):
        if self.phi(i, j) >= 0:
            return "FLUID"
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if self.inside(i + di, j + dj) and self.phi(i + di, j + dj) >= 0:
                return "GHOST"
        return "SOLID"

    def record(self, i, j):
        """Wall point (exact projection on the circle), image point and fit nodes of ghost (i, j)."""
        xg = (i + 0.5, j + 0.5)
        d = math.hypot(xg[0] - self.c[0], xg[1] - self.c[1])
        n = ((xg[0] - self.c[0]) / d, (xg[1] - self.c[1]) / d)
        xw = (self.c[0] + self.r * n[0], self.c[1] + self.r * n[1])
        xi = (2 * xw[0] - xg[0], 2 * xw[1] - xg[1])
        ci, cj = int(math.floor(xi[0])), int(math.floor(xi[1]))
        block = [(a, b) for b in range(cj - 2, cj + 3) for a in range(ci - 2, ci + 3) if self.inside(a, b)]
        cand = [(math.hypot(a + 0.5 - xi[0], b + 0.5 - xi[1]), b, a) for a, b in block if self.kind(a, b) == "FLUID"]
        cand.sort()
        fit = [(a, b) for _, b, a in cand[:12]]
        return xg, xw, n, xi, (ci, cj), block, fit


def draw_point(svg, kind, x, y, scale=1.0):
    if kind == "FLUID":
        svg.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{5 * scale:.1f}" fill="#ffffff" stroke="{FLUID}" stroke-width="1.6"/>')
    elif kind == "GHOST":
        h = 6 * scale
        svg.add(f'<rect x="{x - h:.1f}" y="{y - h:.1f}" width="{2 * h:.1f}" height="{2 * h:.1f}" fill="{GHOST}" stroke="#ffffff" stroke-width="1"/>')
    elif kind == "SOLID":
        svg.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6 * scale:.1f}" fill="{SOLID}"/>')
    elif kind == "FIT":
        svg.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6.5 * scale:.1f}" fill="{FIT}" stroke="#ffffff" stroke-width="1"/>')


def frame(svg, g, s, ox, oy):
    """Grid lines and body; returns the map from grid coordinates to pixels."""
    def px(x, y):
        return ox + s * x, oy + s * (g.ny - y)

    for i in range(g.nx + 1):
        svg.line(*px(i, 0), *px(i, g.ny), GRID)
    for j in range(g.ny + 1):
        svg.line(*px(0, j), *px(g.nx, j), GRID)
    cx, cy = px(*g.c)
    x0, y0 = px(0, g.ny)
    svg.add(f'<clipPath id="dom"><rect x="{x0:.1f}" y="{y0:.1f}" width="{s * g.nx:.1f}" height="{s * g.ny:.1f}"/></clipPath>')
    svg.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{g.r * s:.1f}" fill="{BODY_FILL}" fill-opacity="0.75" stroke="{BODY_EDGE}" stroke-width="2" clip-path="url(#dom)"/>')
    return px


def legend(svg, x, y, rows):
    for k, (kind, label) in enumerate(rows):
        yy = y + 30 * k
        if kind == "LINE":
            svg.line(x - 9, yy, x + 9, yy, ACCENT, 2.2)
        else:
            draw_point(svg, kind, x, yy)
        svg.text(x + 20, yy + 5, label)


def classification(path):
    g = Grid(13, 9, 5.6, 4.4, 3.2)
    s, ox, oy = 46, 30, 30
    svg = Svg(940, 504)
    px = frame(svg, g, s, ox, oy)

    # The five-point Laplacian of one FLUID cell next to the wall reads a ghost.
    fj = int(g.c[1])
    fi = max(i for i in range(g.nx) if g.kind(i, fj) == "GHOST") + 1
    assert g.kind(fi, fj) == "FLUID"
    x0, y0 = px(fi + 0.5, fj + 0.5)
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        svg.line(x0, y0, *px(fi + di + 0.5, fj + dj + 0.5), ACCENT, 2.2)

    for j in range(g.ny):
        for i in range(g.nx):
            draw_point(svg, g.kind(i, j), *px(i + 0.5, j + 0.5))
    svg.add(f'<circle cx="{x0:.1f}" cy="{y0:.1f}" r="9" fill="none" stroke="{ACCENT}" stroke-width="2"/>')

    lx = ox + s * g.nx + 40
    svg.text(lx - 10, 58, "Cell centers", 16, weight="bold")
    legend(svg, lx, 90, [("FLUID", "FLUID: ordinary equation"),
                         ("GHOST", "GHOST: ghost relation (IB1)"),
                         ("SOLID", "SOLID: u = u_body"),
                         ("LINE", "stencil of a FLUID row")])
    svg.text(lx - 10, 250, "A GHOST cell is inside the body", 14)
    svg.text(lx - 10, 270, "with a FLUID star neighbour.", 14)
    svg.text(lx - 10, 300, "A FLUID row next to the wall", 14)
    svg.text(lx - 10, 320, "reads the ghost value as an", 14)
    svg.text(lx - 10, 340, "ordinary unknown.", 14)
    svg.write(path)


def ghost_record(path):
    g = Grid(9, 7, 1.4, 0.6, 3.55)
    s, ox, oy = 62, 30, 30
    svg = Svg(940, 494)
    gi, gj = 3, 2
    assert g.kind(gi, gj) == "GHOST"
    xg, xw, n, xi, (ci, cj), block, fit = g.record(gi, gj)
    assert len(fit) >= 9, len(fit)
    px = frame(svg, g, s, ox, oy)

    # The 5 x 5 search block around the cell that contains the image point.
    bx0, by0 = px(min(a for a, _ in block), max(b for _, b in block) + 1)
    bx1, by1 = px(max(a for a, _ in block) + 1, min(b for _, b in block))
    svg.add(f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bx1 - bx0:.1f}" height="{by1 - by0:.1f}" fill="none" stroke="{FIT}" stroke-width="1.6" stroke-dasharray="6 4"/>')
    hx0, hy0 = px(ci, cj + 1)
    svg.add(f'<rect x="{hx0:.1f}" y="{hy0:.1f}" width="{s}" height="{s}" fill="{FIT}" fill-opacity="0.10"/>')

    for j in range(g.ny):
        for i in range(g.nx):
            kind = "FIT" if (i, j) in fit else g.kind(i, j)
            draw_point(svg, kind, *px(i + 0.5, j + 0.5))

    pg, pw, pi = px(*xg), px(*xw), px(*xi)
    svg.line(*pg, *pw, INK, 1.4, dash="4 3")
    tip = px(xw[0] + 1.75 * n[0], xw[1] + 1.75 * n[1])
    svg.line(*pw, *tip, ACCENT, 2.4, marker="arrA")
    draw_point(svg, "GHOST", *pg, 1.25)
    svg.add(f'<circle cx="{pw[0]:.1f}" cy="{pw[1]:.1f}" r="5" fill="{INK}"/>')
    svg.add(f'<path d="M{pi[0]:.1f},{pi[1] - 8:.1f} L{pi[0] + 8:.1f},{pi[1]:.1f} L{pi[0]:.1f},{pi[1] + 8:.1f} L{pi[0] - 8:.1f},{pi[1]:.1f} z" fill="#ffffff" stroke="{INK}" stroke-width="2"/>')
    svg.text(pg[0] - 12, pg[1] + 22, vec("x", "g", 17), 17, anchor="end")
    svg.text(pw[0] + 12, pw[1] + 22, vec("x", "w", 17), 17)
    svg.text(pi[0] - 12, pi[1] - 10, vec("x", "I", 17), 17, anchor="end")
    svg.text(tip[0] + 8, tip[1] + 4, '<tspan font-weight="bold">n</tspan>', 17, color=ACCENT)

    lx = ox + s * g.nx + 40
    svg.text(lx - 10, 58, "One ghost record", 16, weight="bold")
    legend(svg, lx, 90, [("GHOST", "GHOST; the large one is " + vec("x", "g")),
                         ("FIT", f"fit node ({len(fit)} here, 9 to 12)"),
                         ("FLUID", "FLUID, not selected"),
                         ("SOLID", "SOLID")])
    svg.add(f'<circle cx="{lx:.1f}" cy="210" r="5" fill="{INK}"/>')
    svg.text(lx + 20, 215, "wall point, normal " + '<tspan font-weight="bold" fill="' + ACCENT + '">n</tspan>')
    svg.add(f'<path d="M{lx:.1f},233 L{lx + 7:.1f},240 L{lx:.1f},247 L{lx - 7:.1f},240 z" fill="#ffffff" stroke="{INK}" stroke-width="1.8"/>')
    svg.text(lx + 20, 245, "image point " + vec("x", "I") + " = 2" + vec("x", "w") + " \u2212 " + vec("x", "g"))
    svg.line(lx - 9, 270, lx + 9, 270, FIT, 1.6, dash="6 4")
    svg.text(lx + 20, 275, "5 x 5 block around the cell")
    svg.text(lx + 20, 293, "that contains " + vec("x", "I"))
    svg.text(lx - 10, 340, "The quadratic fitted to the fit", 14)
    svg.text(lx - 10, 360, "nodes, with the wall condition", 14)
    svg.text(lx - 10, 380, "imposed exactly, is evaluated at", 14)
    svg.text(lx - 10, 400, vec("x", "g", 14) + " to give the ghost value.", 14)
    svg.write(path)


if __name__ == "__main__":
    out = sys.argv[1]
    classification(f"{out}/ib-classification.svg")
    ghost_record(f"{out}/ib-ghost-record.svg")
