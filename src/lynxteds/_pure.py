"""The same distance without the compiled kernel: Zhang and Shasha's dynamic program in plain Python, on lists.

Used only when the compiled kernel (`_kernel`) cannot be imported (see fast_teds). The additions are made in the same order as in
the compiled program, so the scores are the same to the last bit; it is far slower.
"""
from __future__ import annotations


def distance(lab1, l1, kr1, lab2, l2, kr2, t1=None, t2=None, cost=None):
    """the tree edit distance; with cost (a list of rows), two cells with the same spans cost their texts' distance"""
    words = cost is not None
    one, zero = (1.0, 0.0) if words else (1, 0)
    n1, n2 = len(lab1), len(lab2)
    td = [[zero] * n2 for _ in range(n1)]
    for i in kr1:
        il = l1[i]
        m = i - il + 2
        for j in kr2:
            jl = l2[j]
            n = j - jl + 2
            fd = [[zero] * n for _ in range(m)]
            for x in range(1, m):
                fd[x][0] = fd[x - 1][0] + one
            top = fd[0]
            for y in range(1, n):
                top[y] = top[y - 1] + one
            for x in range(1, m):
                px = x + il - 1
                lx = l1[px]
                whole = lx == il
                a = lab1[px]
                row, up, tdr = fd[x], fd[x - 1], td[px]
                back = fd[lx - il]
                for y in range(1, n):
                    py = y + jl - 1
                    d = up[y] + one
                    e = row[y - 1] + one
                    if e < d:
                        d = e
                    if whole and l2[py] == jl:
                        if a != lab2[py]:
                            r = one
                        elif words and t1[px] >= 0:
                            r = cost[t1[px]][t2[py]]
                        else:
                            r = zero
                        e = up[y - 1] + r
                        if e < d:
                            d = e
                        row[y] = d
                        tdr[py] = d
                    else:
                        e = back[l2[py] - jl] + tdr[py]
                        if e < d:
                            d = e
                        row[y] = d
    return td[n1 - 1][n2 - 1]


def forest_c(i, j, l1, l2, dele, ins, ren, td):
    """the forest distances of the subtrees rooted at node i and node j, as a list of rows (see the compiled forest_c)"""
    il, jl = l1[i], l2[j]
    m, n = i - il + 2, j - jl + 2
    fd = [[0.0] * n for _ in range(m)]
    for x in range(1, m):
        fd[x][0] = fd[x - 1][0] + dele[x + il - 1]
    top = fd[0]
    for y in range(1, n):
        top[y] = top[y - 1] + ins[y + jl - 1]
    for x in range(1, m):
        px = x + il - 1
        lx = l1[px]
        whole = lx == il
        dx = dele[px]
        row, up, tdr, rr = fd[x], fd[x - 1], td[px], ren[px]
        back = fd[lx - il]
        for y in range(1, n):
            py = y + jl - 1
            d = up[y] + dx
            e = row[y - 1] + ins[py]
            if e < d:
                d = e
            if whole and l2[py] == jl:
                e = up[y - 1] + rr[py]
            else:
                e = back[l2[py] - jl] + tdr[py]
            if e < d:
                d = e
            row[y] = d
    return fd


def distance_c(l1, kr1, l2, kr2, dele, ins, ren, td):
    """the distance of two general trees with the caller's costs (dele[i], ins[j], ren[i][j]); td (n1 rows of n2) is filled with
    the distance of every pair of subtrees. The same program as the compiled distance_c."""
    n1, n2 = len(l1), len(l2)
    if n1 == 0 or n2 == 0:
        raise ValueError("an empty tree")
    for i in kr1:
        il = l1[i]
        m = i - il + 2
        for j in kr2:
            jl = l2[j]
            n = j - jl + 2
            fd = [[0.0] * n for _ in range(m)]
            for x in range(1, m):
                fd[x][0] = fd[x - 1][0] + dele[x + il - 1]
            top = fd[0]
            for y in range(1, n):
                top[y] = top[y - 1] + ins[y + jl - 1]
            for x in range(1, m):
                px = x + il - 1
                lx = l1[px]
                whole = lx == il
                dx = dele[px]
                row, up, tdr, rr = fd[x], fd[x - 1], td[px], ren[px]
                back = fd[lx - il]
                for y in range(1, n):
                    py = y + jl - 1
                    d = up[y] + dx
                    e = row[y - 1] + ins[py]
                    if e < d:
                        d = e
                    if whole and l2[py] == jl:
                        e = up[y - 1] + rr[py]
                        if e < d:
                            d = e
                        row[y] = d
                        tdr[py] = d
                    else:
                        e = back[l2[py] - jl] + tdr[py]
                        if e < d:
                            d = e
                        row[y] = d
    return td[n1 - 1][n2 - 1]
