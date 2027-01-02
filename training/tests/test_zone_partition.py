from tempo_training.models.zone_partition import assess, partition


def test_partition():
    graph = {str(i): [str(j) for j in range(10) if abs(i - j) == 1] for i in range(10)}
    graph["island"] = []
    for seed in range(12):
        zones = partition(graph, seed)
        assert sorted(k for z in zones for k in z) == sorted(graph)
        assert max(map(len, zones)) <= 4
        assert assess(graph, zones)["disconnected"] == 0
        assert ["island"] in zones
        assert zones == partition(graph, seed)
