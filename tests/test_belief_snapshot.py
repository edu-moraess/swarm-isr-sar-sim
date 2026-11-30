from dataclasses import FrozenInstanceError

import pytest

from swarm_core.belief import BeliefGrid
from swarm_core.config import NetworkConfig
from swarm_core.contracts import BeliefSnapshot
from swarm_core.gossip import GossipNode, make_gossip_swarm
from swarm_core.messages import Observation, ObservationBatch
from swarm_core.network import make_network
from swarm_core.rng import RNGManager


def make_batch(origin, seq, cell, detected=True):
    observation = Observation(
        origin, seq, cell, detected, 0.92, 0.02, float(seq)
    )
    return ObservationBatch(origin, seq, float(seq), [observation])


def make_node(agent_id=1, n_cells=10):
    return GossipNode(agent_id, BeliefGrid(n_cells, prior=0.2))


def test_node_snapshot_is_immutable_and_detached():
    node = make_node()
    node.record_local(make_batch(1, 1, 2))
    snapshot = node.belief_snapshot(1.0)

    assert isinstance(snapshot, BeliefSnapshot)
    assert snapshot.source_id == 1
    assert snapshot.timestamp_s == 1.0
    assert type(snapshot.probabilities) is tuple
    assert snapshot.applied_watermarks == ((1, 1),)

    with pytest.raises(FrozenInstanceError):
        snapshot.timestamp_s = 2.0

    previous = snapshot.probabilities
    node.record_local(make_batch(1, 2, 3))
    assert snapshot.probabilities == previous
    assert snapshot.applied_watermarks == ((1, 1),)


def test_snapshot_watermarks_are_sorted_and_immutable():
    node = make_node()
    node.record_local(make_batch(3, 1, 3))
    node.record_local(make_batch(1, 1, 1))
    node.record_local(make_batch(2, 1, 2))

    snapshot = node.belief_snapshot(3.0)
    assert snapshot.applied_watermarks == ((1, 1), (2, 1), (3, 1))
    assert type(snapshot.applied_watermarks) is tuple
    assert all(type(item) is tuple for item in snapshot.applied_watermarks)


def test_out_of_order_batches_preserve_contiguous_application():
    node = make_node()

    assert node.ingest(make_batch(2, 2, 2)) == 0
    assert node.applied_hwm.get(2, 0) == 0
    assert node.belief.watermark(2) == -1

    assert node.ingest(make_batch(2, 1, 1)) == 2
    assert node.applied_hwm[2] == 2
    assert node.belief.watermark(2) == 2

    snapshot = node.belief_snapshot(2.0)
    assert snapshot.applied_watermarks == ((2, 2),)


def test_duplicate_batch_is_idempotent():
    node = make_node()
    batch = make_batch(1, 1, 4)

    first = node.ingest(batch)
    probability = node.belief.p(4)
    second = node.ingest(batch)

    assert first == 1
    assert second == 0
    assert node.belief.p(4) == pytest.approx(probability)
    assert node.belief.watermark(1) == 1


def test_snapshot_rejects_invalid_mutable_payload():
    with pytest.raises(ValueError):
        BeliefSnapshot(
            source_id=1,
            timestamp_s=0.0,
            probabilities=[0.1, 0.2],
            applied_watermarks=(),
        )

    with pytest.raises(ValueError):
        BeliefSnapshot(
            source_id=1,
            timestamp_s=0.0,
            probabilities=(0.1,),
            applied_watermarks=[[1, 2]],
        )


def test_swarm_exposes_agent_snapshots_in_deterministic_order():
    rng = RNGManager(0).spawn("net")[0]
    net = make_network(NetworkConfig(), "clean", rng)
    swarm = make_gossip_swarm([3, 1, 2], 10, net, prior=0.2)

    snapshots = swarm.belief_snapshots(5.0)

    assert list(snapshots) == [1, 2, 3]
    assert all(s.source_id == agent_id for agent_id, s in snapshots.items())
    assert all(s.timestamp_s == 5.0 for s in snapshots.values())


def test_snapshot_is_local_to_each_agent():
    rng = RNGManager(4).spawn("net")[0]
    net = make_network(NetworkConfig(), "clean", rng)
    swarm = make_gossip_swarm([1, 2], 10, net, prior=0.2)

    swarm.nodes[1].record_local(make_batch(1, 1, 4))
    snapshots = swarm.belief_snapshots(1.0)

    assert snapshots[1].probabilities != snapshots[2].probabilities
    assert snapshots[1].applied_watermarks == ((1, 1),)
    assert snapshots[2].applied_watermarks == ()


def test_canonical_batch_update_matches_direct_belief_grid():
    node = make_node()
    reference = BeliefGrid(10, prior=0.2)
    batch = ObservationBatch(
        1,
        1,
        1.0,
        [
            Observation(1, 1, 1, True, 0.92, 0.02, 1.0),
            Observation(1, 1, 2, False, 0.92, 0.02, 1.0),
        ],
    )

    expected = reference.update_batch(batch)
    actual = node._apply_one(batch)

    assert actual == expected == 2
    assert node.belief.probabilities().tolist() == pytest.approx(
        reference.probabilities().tolist()
    )
    assert node.belief.watermark(1) == 1
