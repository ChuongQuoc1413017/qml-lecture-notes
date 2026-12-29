def dla(generators):
    """All Pauli words reached by nested commutators. A word is a pair (x, z) of bit masks."""
    anticommute = lambda p, q: ((p[0] & q[1]).bit_count() + (p[1] & q[0]).bit_count()) % 2
    found, frontier = set(generators), list(generators)
    while frontier:
        p = frontier.pop()
        for g in generators:
            q = (p[0] ^ g[0], p[1] ^ g[1])
            if anticommute(p, g) and q not in found:
                found.add(q); frontier.append(q)
    return found
