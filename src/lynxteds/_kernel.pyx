# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The tree edit distance, compiled ahead of time (Cython).

Zhang and Shasha's dynamic program on post-order arrays. These are the two loops of LynxTEDS 0.1.0 (there compiled by Numba), statement
for statement and in the same order, so every addition happens in the same order and the scores are the same to the last bit.

    lab   the label of each node (post-order)          l    the leftmost leaf of each node
    kr    the keyroots, ascending                      t    each node's text id (-1 = not a cell)
    cost  cost[i, j] = the texts' normalised Levenshtein distance
    td    the distance of every pair of subtrees       fd   the forest distances of the current pair of keyroots

Build with LYNXTEDS_CHECKED=1 to turn Cython's bounds checks on (see setup.py); the release build has them off.
"""
import numpy as np

from libc.stdint cimport int32_t, int64_t


def distance_s(const int64_t[::1] lab1, const int64_t[::1] l1, const int64_t[::1] kr1,
               const int64_t[::1] lab2, const int64_t[::1] l2, const int64_t[::1] kr2):
    """the structure distance: rename 0 or 1"""
    cdef Py_ssize_t n1 = lab1.shape[0], n2 = lab2.shape[0]
    if n1 == 0 or n2 == 0:
        raise ValueError("an empty tree")
    cdef int32_t[:, ::1] td = np.zeros((n1, n2), np.int32)
    cdef int32_t[:, ::1] fd = np.zeros((n1 + 1, n2 + 1), np.int32)
    cdef Py_ssize_t a, b, i, j, il, jl, m, n, x, y, px, py, lx
    cdef int32_t d, e
    with nogil:
        for a in range(kr1.shape[0]):
            i = kr1[a]
            il = l1[i]
            m = i - il + 2
            for b in range(kr2.shape[0]):
                j = kr2[b]
                jl = l2[j]
                n = j - jl + 2
                fd[0, 0] = 0
                for x in range(1, m):
                    fd[x, 0] = fd[x - 1, 0] + 1
                for y in range(1, n):
                    fd[0, y] = fd[0, y - 1] + 1
                for x in range(1, m):
                    px = x + il - 1
                    lx = l1[px]
                    for y in range(1, n):
                        py = y + jl - 1
                        d = fd[x - 1, y] + 1
                        e = fd[x, y - 1] + 1
                        if e < d:
                            d = e
                        if lx == il and l2[py] == jl:
                            e = fd[x - 1, y - 1] + (1 if lab1[px] != lab2[py] else 0)
                            if e < d:
                                d = e
                            fd[x, y] = d
                            td[px, py] = d
                        else:
                            e = fd[lx - il, l2[py] - jl] + td[px, py]
                            if e < d:
                                d = e
                            fd[x, y] = d
    return int(td[n1 - 1, n2 - 1])


def distance_w(const int64_t[::1] lab1, const int64_t[::1] l1, const int64_t[::1] kr1, const int64_t[::1] t1,
               const int64_t[::1] lab2, const int64_t[::1] l2, const int64_t[::1] kr2, const int64_t[::1] t2,
               const double[:, ::1] cost):
    """the distance with text: two cells with the same spans cost their texts' normalised Levenshtein distance"""
    cdef Py_ssize_t n1 = lab1.shape[0], n2 = lab2.shape[0]
    if n1 == 0 or n2 == 0:
        raise ValueError("an empty tree")
    cdef double[:, ::1] td = np.zeros((n1, n2), np.float64)
    cdef double[:, ::1] fd = np.zeros((n1 + 1, n2 + 1), np.float64)
    cdef Py_ssize_t a, b, i, j, il, jl, m, n, x, y, px, py, lx
    cdef double d, e, r
    with nogil:
        for a in range(kr1.shape[0]):
            i = kr1[a]
            il = l1[i]
            m = i - il + 2
            for b in range(kr2.shape[0]):
                j = kr2[b]
                jl = l2[j]
                n = j - jl + 2
                fd[0, 0] = 0.0
                for x in range(1, m):
                    fd[x, 0] = fd[x - 1, 0] + 1.0
                for y in range(1, n):
                    fd[0, y] = fd[0, y - 1] + 1.0
                for x in range(1, m):
                    px = x + il - 1
                    lx = l1[px]
                    for y in range(1, n):
                        py = y + jl - 1
                        d = fd[x - 1, y] + 1.0
                        e = fd[x, y - 1] + 1.0
                        if e < d:
                            d = e
                        if lx == il and l2[py] == jl:
                            if lab1[px] != lab2[py]:
                                r = 1.0
                            elif t1[px] >= 0:
                                r = cost[t1[px], t2[py]]
                            else:
                                r = 0.0
                            e = fd[x - 1, y - 1] + r
                            if e < d:
                                d = e
                            fd[x, y] = d
                            td[px, py] = d
                        else:
                            e = fd[lx - il, l2[py] - jl] + td[px, py]
                            if e < d:
                                d = e
                            fd[x, y] = d
    return float(td[n1 - 1, n2 - 1])


def forest_c(Py_ssize_t i, Py_ssize_t j, const int64_t[::1] l1, const int64_t[::1] l2,
             const double[::1] dele, const double[::1] ins, const double[:, ::1] ren, const double[:, ::1] td,
             double[:, ::1] fd):
    """the forest distances of the subtrees rooted at node i of the first tree and node j of the second, into fd
    (fd[x, y] = the first x nodes of one against the first y nodes of the other, in post-order). td is the table
    distance_c filled. The same additions, in the same order, as distance_c: the list of matched nodes is walked back on it."""
    cdef Py_ssize_t il = l1[i], jl = l2[j]
    cdef Py_ssize_t m = i - il + 2, n = j - jl + 2
    cdef Py_ssize_t x, y, px, py, lx
    cdef double d, e
    with nogil:
        fd[0, 0] = 0.0
        for x in range(1, m):
            fd[x, 0] = fd[x - 1, 0] + dele[x + il - 1]
        for y in range(1, n):
            fd[0, y] = fd[0, y - 1] + ins[y + jl - 1]
        for x in range(1, m):
            px = x + il - 1
            lx = l1[px]
            for y in range(1, n):
                py = y + jl - 1
                d = fd[x - 1, y] + dele[px]
                e = fd[x, y - 1] + ins[py]
                if e < d:
                    d = e
                if lx == il and l2[py] == jl:
                    e = fd[x - 1, y - 1] + ren[px, py]
                else:
                    e = fd[lx - il, l2[py] - jl] + td[px, py]
                if e < d:
                    d = e
                fd[x, y] = d


def distance_c(const int64_t[::1] l1, const int64_t[::1] kr1, const int64_t[::1] l2, const int64_t[::1] kr2,
               const double[::1] dele, const double[::1] ins, const double[:, ::1] ren, double[:, ::1] td):
    """the distance of two general trees with the caller's costs: dele[i] to delete node i of the first tree, ins[j] to insert
    node j of the second, ren[i, j] to turn node i into node j. td (n1 x n2) is filled with the distance of every pair of
    subtrees (the list of matched nodes is read back from it)."""
    cdef Py_ssize_t n1 = l1.shape[0], n2 = l2.shape[0]
    if n1 == 0 or n2 == 0:
        raise ValueError("an empty tree")
    cdef double[:, ::1] fd = np.zeros((n1 + 1, n2 + 1), np.float64)
    cdef Py_ssize_t a, b, i, j, il, jl, m, n, x, y, px, py, lx
    cdef double d, e
    with nogil:
        for a in range(kr1.shape[0]):
            i = kr1[a]
            il = l1[i]
            m = i - il + 2
            for b in range(kr2.shape[0]):
                j = kr2[b]
                jl = l2[j]
                n = j - jl + 2
                fd[0, 0] = 0.0
                for x in range(1, m):
                    fd[x, 0] = fd[x - 1, 0] + dele[x + il - 1]
                for y in range(1, n):
                    fd[0, y] = fd[0, y - 1] + ins[y + jl - 1]
                for x in range(1, m):
                    px = x + il - 1
                    lx = l1[px]
                    for y in range(1, n):
                        py = y + jl - 1
                        d = fd[x - 1, y] + dele[px]
                        e = fd[x, y - 1] + ins[py]
                        if e < d:
                            d = e
                        if lx == il and l2[py] == jl:
                            e = fd[x - 1, y - 1] + ren[px, py]
                            if e < d:
                                d = e
                            fd[x, y] = d
                            td[px, py] = d
                        else:
                            e = fd[lx - il, l2[py] - jl] + td[px, py]
                            if e < d:
                                d = e
                            fd[x, y] = d
    return float(td[n1 - 1, n2 - 1])
