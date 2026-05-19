import networkx as nx


def erdos_renyi_graph(n, p, seed=None):
    """
    G(n, p): n nodes, each edge appears independently with probability p
    """
    G = nx.erdos_renyi_graph(n, p, seed=seed)

    for u, v in G.edges():
        G[u][v]["weight"] = 1.0

    return G


def random_regular_graph(n, d, seed=None):
    """
    d-regular graph on n nodes
    """
    G = nx.random_regular_graph(d, n, seed=seed)

    for u, v in G.edges():
        G[u][v]["weight"] = 1.0

    return G


def planted_partition_graph(total_n, p_in, p_out, seed=None):
    """
    Two equal-sized communities
    """
    assert total_n % 2 == 0

    num_communities = 2
    nodes_per_community = total_n // 2

    G = nx.planted_partition_graph(
        num_communities,
        nodes_per_community,
        p_in,
        p_out,
        seed=seed,
    )

    for u, v in G.edges():
        G[u][v]["weight"] = 1.0

    return G