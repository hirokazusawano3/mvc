"""Minimum Vertex Cover: Fast Exact Graph Kernel — make.fun entry.

Reads one case file from the input directory (the only <id>.in there,
or MAKEFUN_INPUT_DIR), and writes one answer per graph to
<id>.out in the output directory (or MAKEFUN_OUTPUT_DIR): the size
of a minimum vertex cover, one plain decimal integer per line.

Input format (from the brief): line 1 is T, the number of graphs.
Each graph is a line "N M" (vertices 0..N-1, N from 1 to 40), then M
lines "u v" of undirected edges. Edges may repeat; self loops do not
occur. The program is run once per case as python3 -P -s main.py
with the standard library only.

Method: a minimum vertex cover is the complement of a maximum
independent set, and a maximum independent set in G is a maximum
clique in the complement graph. So each graph is solved as a maximum
clique problem on bitmasks with Tomita's MCQ branch and bound:
greedy graph colouring of the candidate set gives the upper bound
that prunes the search. N is at most 40, so every set fits in one
Python int and neighbourhood intersections are single ANDs.
"""

import os
import sys

# ---------------------------------------------------------------------
# Why this shape (design notes)
#
# The traps the brief warns about, and how this program steps over
# each of them:
#   * Repeated edges: adjacency is a bitmask, so a duplicate edge
#     sets a bit that is already set. Nothing counts edges twice,
#     and a complete graph is recognised by its masks, not by
#     counting M against N(N-1)/2.
#   * Undirected edges: both endpoints get each other's bit, always.
#   * Isolated vertices: they are in every maximum independent set
#     and in no minimum cover; the clique search handles them
#     naturally since they are adjacent to everything in the
#     complement graph, and the M == 0 fast path answers 0 at once.
#   * Every graph is answered, in input order, one per line —
#     including a graph with no edges (answer 0, still a line).
#   * The search is exact. Greedy covers and maximal matchings only
#     bound the answer; the colouring bound below is what makes the
#     exact search fast enough to be the whole program.
#
# Colouring bound: greedy-colour the candidates so that colour
# classes are independent sets in the complement graph; a clique
# takes at most one vertex per colour, so if the current clique
# size plus a vertex's colour number cannot beat the best clique
# found, that vertex — and every vertex coloured no higher, since
# the list is processed in colour order — is pruned.
# ---------------------------------------------------------------------


def max_clique_size(comp, n):
    """Size of a maximum clique; comp[v] is v's bitmask in the graph."""
    # Seed the bound with a greedy clique: walk vertices in a fixed
    # order, keeping each one that is adjacent to all already kept.
    # A strong early incumbent is what lets the colour bound prune;
    # without it the first deep branches run almost unpruned.
    seed = 0
    seed_mask = 0
    for v in range(n):
        if seed_mask & ~comp[v] == 0:
            seed_mask |= 1 << v
            seed += 1
    best = [seed]

    def colour_sort(cands):
        """Greedy colouring; returns (order, colours) with colours
        non-decreasing along order, so bounds tighten as we pop.
        Colour classes are kept as bitmasks: a vertex joins a class
        exactly when its row of the graph shares no bit with it."""
        order = []
        colours = []
        rest = cands[:]
        colour = 0
        while rest:
            colour += 1
            class_mask = 0
            left = []
            for v in rest:
                if comp[v] & class_mask == 0:
                    class_mask |= 1 << v
                    order.append(v)
                    colours.append(colour)
                else:
                    left.append(v)
            rest = left
        return order, colours

    def expand(size, cands):
        if not cands:
            if size > best[0]:
                best[0] = size
            return
        order, colours = colour_sort(cands)
        for i in range(len(order) - 1, -1, -1):
            if size + colours[i] <= best[0]:
                return
            v = order[i]
            neighbours = [u for u in order[:i] if (comp[v] >> u) & 1]
            expand(size + 1, neighbours)

    expand(0, list(range(n)))
    return best[0]


def min_vertex_cover(n, edges):
    """Exact minimum vertex cover size for one graph."""
    if n <= 1 or not edges:
        return 0
    adj = [0] * n
    for u, v in edges:
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    full = (1 << n) - 1
    if all(adj[v] == (full ^ (1 << v)) for v in range(n)):
        return n - 1  # complete graph: leave any one vertex out
    comp = [full ^ (adj[v] | (1 << v)) for v in range(n)]
    alpha = max_clique_size(comp, n)
    return n - alpha


def solve(data):
    """Parse the whole case and return the list of answers."""
    nums = list(map(int, data.split()))
    if not nums:
        return []
    t = nums[0]
    pos = 1
    answers = []
    for _ in range(t):
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        edges = []
        for _ in range(m):
            edges.append((nums[pos], nums[pos + 1]))
            pos += 2
        answers.append(min_vertex_cover(n, edges))
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    if not names:
        return
    name = sorted(names)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        answers = solve(fh.read().decode())
    try:
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("".join(f"{a}\n" for a in answers))
    except OSError:
        # Local fallback: print so a human can see the answers.
        sys.stdout.write("".join(f"{a}\n" for a in answers))


if __name__ == "__main__":
    main()
